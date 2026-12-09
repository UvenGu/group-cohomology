#include "finite_group.h"

#include <bit>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <utility>

namespace morava {
namespace {

class Json
{
public:
    enum class Kind { null_value, boolean, number, string, array, object };
    using Array = std::vector<Json>;
    using Object = std::unordered_map<std::string, Json>;

    Json() = default;
    explicit Json(bool value) : kind_(Kind::boolean), boolean_(value) {}
    explicit Json(std::uint64_t value) : kind_(Kind::number), number_(value) {}
    explicit Json(std::string value)
        : kind_(Kind::string), string_(std::move(value))
    {}
    explicit Json(Array value) : kind_(Kind::array), array_(std::move(value)) {}
    explicit Json(Object value)
        : kind_(Kind::object), object_(std::move(value))
    {}

    [[nodiscard]] Kind kind() const noexcept { return kind_; }

    [[nodiscard]] std::uint64_t number() const
    {
        require(Kind::number);
        return number_;
    }

    [[nodiscard]] bool boolean() const
    {
        require(Kind::boolean);
        return boolean_;
    }

    [[nodiscard]] const std::string& string() const
    {
        require(Kind::string);
        return string_;
    }

    [[nodiscard]] const Array& array() const
    {
        require(Kind::array);
        return array_;
    }

    [[nodiscard]] const Object& object() const
    {
        require(Kind::object);
        return object_;
    }

private:
    Kind kind_ = Kind::null_value;
    bool boolean_ = false;
    std::uint64_t number_ = 0;
    std::string string_;
    Array array_;
    Object object_;

    void require(Kind expected) const
    {
        if (kind_ != expected)
            throw std::runtime_error("JSON value has the wrong type");
    }
};

class JsonParser
{
public:
    explicit JsonParser(std::string source) : source_(std::move(source)) {}

    [[nodiscard]] Json parse()
    {
        Json result = parse_value();
        skip_space();
        if (position_ != source_.size())
            fail("unexpected trailing input");
        return result;
    }

private:
    std::string source_;
    std::size_t position_ = 0;

    [[noreturn]] void fail(const char* message) const
    {
        std::size_t line = 1;
        std::size_t column = 1;
        for (std::size_t i = 0; i < position_ && i < source_.size(); ++i) {
            if (source_[i] == '\n') {
                ++line;
                column = 1;
            }
            else {
                ++column;
            }
        }
        std::ostringstream output;
        output << "JSON parse error at " << line << ':' << column
               << ": " << message;
        throw std::runtime_error(output.str());
    }

    void skip_space() noexcept
    {
        while (position_ < source_.size()) {
            const char c = source_[position_];
            if (c != ' ' && c != '\n' && c != '\r' && c != '\t')
                break;
            ++position_;
        }
    }

    [[nodiscard]] bool consume(char expected) noexcept
    {
        skip_space();
        if (position_ < source_.size() && source_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    void expect(char expected)
    {
        if (!consume(expected))
            fail("unexpected character");
    }

    [[nodiscard]] Json parse_value()
    {
        skip_space();
        if (position_ == source_.size())
            fail("unexpected end of input");

        switch (source_[position_]) {
        case '{': return parse_object();
        case '[': return parse_array();
        case '"': return Json(parse_string());
        case 't': parse_keyword("true"); return Json(true);
        case 'f': parse_keyword("false"); return Json(false);
        case 'n': parse_keyword("null"); return Json();
        default:
            if (source_[position_] >= '0' && source_[position_] <= '9')
                return Json(parse_number());
            fail("unsupported value");
        }
    }

    void parse_keyword(std::string_view keyword)
    {
        if (source_.compare(position_, keyword.size(), keyword) != 0)
            fail("invalid keyword");
        position_ += keyword.size();
    }

    [[nodiscard]] std::uint64_t parse_number()
    {
        std::uint64_t value = 0;
        while (position_ < source_.size()) {
            const char c = source_[position_];
            if (c < '0' || c > '9')
                break;
            const auto digit = static_cast<unsigned>(c - '0');
            if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10)
                fail("integer is too large");
            value = value * 10 + digit;
            ++position_;
        }
        return value;
    }

    [[nodiscard]] std::string parse_string()
    {
        if (source_[position_] != '"')
            fail("expected a string");
        ++position_;
        std::string result;
        while (position_ < source_.size()) {
            const char c = source_[position_++];
            if (c == '"')
                return result;
            if (c == '\\') {
                if (position_ == source_.size())
                    fail("unfinished escape sequence");
                switch (source_[position_++]) {
                case '"': result.push_back('"'); break;
                case '\\': result.push_back('\\'); break;
                case '/': result.push_back('/'); break;
                case 'b': result.push_back('\b'); break;
                case 'f': result.push_back('\f'); break;
                case 'n': result.push_back('\n'); break;
                case 'r': result.push_back('\r'); break;
                case 't': result.push_back('\t'); break;
                default: fail("unsupported string escape");
                }
            }
            else {
                if (static_cast<unsigned char>(c) < 0x20)
                    fail("control character in string");
                result.push_back(c);
            }
        }
        fail("unterminated string");
    }

    [[nodiscard]] Json parse_array()
    {
        expect('[');
        Json::Array result;
        if (consume(']'))
            return Json(std::move(result));
        for (;;) {
            result.push_back(parse_value());
            if (consume(']'))
                return Json(std::move(result));
            expect(',');
        }
    }

    [[nodiscard]] Json parse_object()
    {
        expect('{');
        Json::Object result;
        if (consume('}'))
            return Json(std::move(result));
        for (;;) {
            skip_space();
            std::string key = parse_string();
            expect(':');
            if (!result.emplace(key, parse_value()).second)
                fail("duplicate object key");
            if (consume('}'))
                return Json(std::move(result));
            expect(',');
        }
    }
};

[[nodiscard]] const Json& member(const Json& value, std::string_view key)
{
    const auto& object = value.object();
    const auto it = object.find(std::string(key));
    if (it == object.end())
        throw std::runtime_error("missing JSON member: " + std::string(key));
    return it->second;
}

[[nodiscard]] const Json* optional_member(
    const Json& value,
    std::string_view key)
{
    const auto& object = value.object();
    const auto it = object.find(std::string(key));
    return it == object.end() ? nullptr : &it->second;
}

[[nodiscard]] GroupId resolve_id(
    const GroupDatabase& database,
    const Json& value)
{
    return database.id(value.string());
}

[[nodiscard]] std::vector<GroupElement> parse_dense(
    const Json& value,
    std::size_t expected_size,
    std::uint64_t bound)
{
    const auto& source = member(value, "values").array();
    if (source.size() != expected_size)
        throw std::runtime_error("dense array has the wrong length");

    std::vector<GroupElement> result;
    result.reserve(source.size());
    for (const Json& entry : source) {
        const std::uint64_t number = entry.number();
        if (number >= bound)
            throw std::runtime_error("dense array entry is out of range");
        result.push_back(number);
    }
    return result;
}

[[nodiscard]] std::vector<GroupElement> make_rho(
    const Json& specification,
    const FiniteGroups& groups,
    GroupId normal_id,
    GroupId quotient_id)
{
    const FiniteGroup& normal = groups[normal_id];
    const std::uint64_t normal_order = normal.order();
    const std::uint64_t quotient_order = groups[quotient_id].order();
    const std::string& encoding = member(specification, "encoding").string();
    const auto size = static_cast<std::size_t>(normal_order * quotient_order);

    if (encoding == "dense")
        return parse_dense(specification, size, normal_order);

    std::vector<GroupElement> result(size);
    if (encoding == "identity") {
        for (GroupElement q = 0; q < quotient_order; ++q)
            for (GroupElement n = 0; n < normal_order; ++n)
                result[static_cast<std::size_t>(q * normal_order + n)] = n;
        return result;
    }

    if (encoding == "cyclic_power") {
        if (!normal.has_abelian_coordinates()
            || normal.cyclic_factor_bits.size() != 1)
            throw std::runtime_error("cyclic_power requires a cyclic normal group");
        const auto& multipliers = member(specification, "multipliers").array();
        if (multipliers.size() != quotient_order)
            throw std::runtime_error("wrong number of cyclic-power multipliers");
        for (GroupElement q = 0; q < quotient_order; ++q) {
            const std::uint64_t multiplier =
                multipliers[static_cast<std::size_t>(q)].number();
            for (GroupElement n = 0; n < normal_order; ++n) {
                result[static_cast<std::size_t>(q * normal_order + n)] =
                    (multiplier * n) & (normal_order - 1);
            }
        }
        return result;
    }

    if (encoding == "packed_block_permutation") {
        const std::uint64_t block_bits = member(specification, "block_bits").number();
        if (block_bits == 0 || normal.log_order % block_bits != 0)
            throw std::runtime_error("invalid packed block size");
        const std::size_t block_count = normal.log_order / block_bits;
        const auto& permutations = member(specification, "permutations").array();
        if (permutations.size() != quotient_order)
            throw std::runtime_error("wrong number of block permutations");
        const GroupElement mask = (GroupElement{1} << block_bits) - 1;

        for (GroupElement q = 0; q < quotient_order; ++q) {
            const auto& permutation =
                permutations[static_cast<std::size_t>(q)].array();
            if (permutation.size() != block_count)
                throw std::runtime_error("block permutation has the wrong length");
            std::vector<bool> seen(block_count);
            for (const Json& entry : permutation) {
                const std::uint64_t source = entry.number();
                if (source >= block_count || seen[source])
                    throw std::runtime_error("invalid block permutation");
                seen[source] = true;
            }
            for (GroupElement n = 0; n < normal_order; ++n) {
                GroupElement image = 0;
                for (std::size_t target = 0; target < block_count; ++target) {
                    const auto source = static_cast<std::size_t>(
                        permutation[target].number());
                    image |= ((n >> (source * block_bits)) & mask)
                        << (target * block_bits);
                }
                result[static_cast<std::size_t>(q * normal_order + n)] = image;
            }
        }
        return result;
    }

    throw std::runtime_error("unknown rho encoding: " + encoding);
}

[[nodiscard]] std::vector<GroupElement> make_alpha(
    const Json& specification,
    const FiniteGroups& groups,
    GroupId normal_id,
    GroupId quotient_id)
{
    const FiniteGroup& normal = groups[normal_id];
    const FiniteGroup& quotient = groups[quotient_id];
    const std::uint64_t normal_order = normal.order();
    const std::uint64_t quotient_order = quotient.order();
    const std::string& encoding = member(specification, "encoding").string();
    const auto size = static_cast<std::size_t>(quotient_order * quotient_order);

    if (encoding == "dense")
        return parse_dense(specification, size, normal_order);
    if (encoding == "zero")
        return std::vector<GroupElement>(size, 0);

    if (encoding == "bilinear_f2") {
        if (normal_order != 2 || !quotient.has_abelian_coordinates()
            || quotient.cyclic_factor_bits.size() != quotient.log_order)
            throw std::runtime_error(
                "bilinear_f2 requires N=C2 and an elementary abelian quotient");

        std::vector<std::pair<unsigned, unsigned>> pairs;
        for (const Json& pair_value : member(specification, "pairs").array()) {
            const auto& pair = pair_value.array();
            if (pair.size() != 2 || pair[0].number() >= quotient.log_order
                || pair[1].number() >= quotient.log_order)
                throw std::runtime_error("invalid bilinear_f2 pair");
            pairs.emplace_back(
                static_cast<unsigned>(pair[0].number()),
                static_cast<unsigned>(pair[1].number()));
        }

        std::vector<GroupElement> result(size);
        for (GroupElement q = 0; q < quotient_order; ++q) {
            for (GroupElement r = 0; r < quotient_order; ++r) {
                unsigned value = 0;
                for (const auto [left_bit, right_bit] : pairs)
                    value ^= static_cast<unsigned>(
                        ((q >> left_bit) & 1) & ((r >> right_bit) & 1));
                result[static_cast<std::size_t>(q * quotient_order + r)] = value;
            }
        }
        return result;
    }

    throw std::runtime_error("unknown alpha encoding: " + encoding);
}

void validate_extension(
    const FiniteGroups& groups,
    const FiniteGroup::Extension& extension)
{
    const std::uint64_t normal_order = groups[extension.N].order();
    const std::uint64_t quotient_order = groups[extension.Q].order();
    if (extension.rho.size() != normal_order * quotient_order
        || extension.alpha.size() != quotient_order * quotient_order)
        throw std::runtime_error("extension table has the wrong size");

    for (GroupElement q = 0; q < quotient_order; ++q) {
        std::vector<bool> seen(static_cast<std::size_t>(normal_order));
        for (GroupElement n = 0; n < normal_order; ++n) {
            const GroupElement image = extension.rho[static_cast<std::size_t>(
                q * normal_order + n)];
            if (image >= normal_order || seen[static_cast<std::size_t>(image)])
                throw std::runtime_error("rho[q] is not a permutation of N");
            seen[static_cast<std::size_t>(image)] = true;
        }
        if (extension.rho[static_cast<std::size_t>(q * normal_order)] != 0
            || extension.alpha[static_cast<std::size_t>(q * quotient_order)] != 0
            || extension.alpha[static_cast<std::size_t>(q)] != 0)
            throw std::runtime_error("extension data is not normalized");
    }
    for (GroupElement n = 0; n < normal_order; ++n) {
        if (extension.rho[static_cast<std::size_t>(n)] != n)
            throw std::runtime_error("rho[1] is not the identity of N");
    }
}

void hash_word(std::uint64_t& hash, std::uint64_t value) noexcept
{
    constexpr std::uint64_t prime = 1099511628211ull;
    for (unsigned i = 0; i < 8; ++i) {
        hash ^= static_cast<std::uint8_t>(value >> (8 * i));
        hash *= prime;
    }
}

[[nodiscard]] std::uint64_t definition_hash(
    const GroupDatabase& database,
    const FiniteGroup& group)
{
    std::uint64_t hash = 1469598103934665603ull;
    hash_word(hash, group.log_order);
    hash_word(hash, group.cyclic_factor_bits.size());
    for (const std::uint8_t bits : group.cyclic_factor_bits)
        hash_word(hash, bits);
    if (!group.extension) {
        hash_word(hash, 0);
        return hash;
    }

    const auto& extension = *group.extension;
    hash_word(hash, 1);
    hash_word(hash, database.definition_hashes[extension.N]);
    hash_word(hash, database.definition_hashes[extension.Q]);
    for (const GroupElement value : extension.rho)
        hash_word(hash, value);
    for (const GroupElement value : extension.alpha)
        hash_word(hash, value);
    return hash;
}

[[nodiscard]] std::uint32_t read_u32(std::istream& input)
{
    std::array<unsigned char, 4> bytes{};
    input.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
    return static_cast<std::uint32_t>(bytes[0])
        | (static_cast<std::uint32_t>(bytes[1]) << 8)
        | (static_cast<std::uint32_t>(bytes[2]) << 16)
        | (static_cast<std::uint32_t>(bytes[3]) << 24);
}

[[nodiscard]] std::uint64_t read_u64(std::istream& input)
{
    const std::uint64_t low = read_u32(input);
    const std::uint64_t high = read_u32(input);
    return low | (high << 32);
}

void write_u32(std::ostream& output, std::uint32_t value)
{
    const std::array<unsigned char, 4> bytes{
        static_cast<unsigned char>(value),
        static_cast<unsigned char>(value >> 8),
        static_cast<unsigned char>(value >> 16),
        static_cast<unsigned char>(value >> 24)};
    output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

void write_u64(std::ostream& output, std::uint64_t value)
{
    write_u32(output, static_cast<std::uint32_t>(value));
    write_u32(output, static_cast<std::uint32_t>(value >> 32));
}

[[nodiscard]] std::optional<CayleyTable> read_table(
    const std::filesystem::path& file,
    std::uint64_t order,
    std::uint64_t hash)
{
    std::ifstream input(file, std::ios::binary);
    if (!input)
        return std::nullopt;

    std::array<char, 8> magic{};
    input.read(magic.data(), magic.size());
    if (!input || std::string_view(magic.data(), magic.size()) != "MRCAYL01"
        || read_u32(input) != 1 || read_u32(input) != sizeof(std::uint32_t)
        || read_u64(input) != order || read_u64(input) != hash
        || read_u64(input) != order * order)
        return std::nullopt;

    CayleyTable table(static_cast<std::size_t>(order * order));
    for (std::uint32_t& value : table) {
        value = read_u32(input);
        if (!input)
            return std::nullopt;
        if (value >= order)
            return std::nullopt;
    }
    return table;
}

void write_table(
    const std::filesystem::path& file,
    std::uint64_t order,
    std::uint64_t hash,
    const CayleyTable& table)
{
    if (file.empty())
        return;
    if (!file.parent_path().empty())
        std::filesystem::create_directories(file.parent_path());
    const std::filesystem::path temporary = file.string() + ".tmp";
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output)
        throw std::runtime_error("cannot write Cayley table: " + temporary.string());

    output.write("MRCAYL01", 8);
    write_u32(output, 1);
    write_u32(output, sizeof(std::uint32_t));
    write_u64(output, order);
    write_u64(output, hash);
    write_u64(output, table.size());
    for (const std::uint32_t value : table)
        write_u32(output, value);
    output.close();
    if (!output)
        throw std::runtime_error("failed while writing Cayley table");
    std::filesystem::rename(temporary, file);
}

} // namespace

GroupId GroupDatabase::id(std::string_view key) const
{
    const auto it = ids.find(std::string(key));
    if (it == ids.end())
        throw std::out_of_range("unknown group key: " + std::string(key));
    return it->second;
}

namespace {

[[nodiscard]] std::uint64_t recursive_cost(
    const FiniteGroups& groups,
    GroupId group_id,
    std::vector<std::optional<std::uint64_t>>& memo)
{
    if (memo[group_id])
        return *memo[group_id];
    const FiniteGroup& group = groups[group_id];
    if (!group.extension)
        return *(memo[group_id] = 1);

    const std::uint64_t normal = recursive_cost(
        groups, group.extension->N, memo);
    const std::uint64_t quotient = recursive_cost(
        groups, group.extension->Q, memo);
    constexpr std::uint64_t maximum =
        std::numeric_limits<std::uint64_t>::max();
    if (normal > (maximum - quotient - 1) / 2)
        return *(memo[group_id] = maximum);
    return *(memo[group_id] = 2 * normal + quotient + 1);
}

[[nodiscard]] unsigned extension_depth(
    const FiniteGroups& groups,
    GroupId group_id,
    std::vector<std::optional<unsigned>>& memo)
{
    if (memo[group_id])
        return *memo[group_id];
    const FiniteGroup& group = groups[group_id];
    if (!group.extension)
        return *(memo[group_id] = 0);
    return *(memo[group_id] = 1 + std::max(
        extension_depth(groups, group.extension->N, memo),
        extension_depth(groups, group.extension->Q, memo)));
}

[[nodiscard]] std::size_t extension_data_bytes(
    const FiniteGroups& groups,
    GroupId group_id,
    std::unordered_set<GroupId>& visited)
{
    if (!visited.insert(group_id).second)
        return 0;
    const FiniteGroup& group = groups[group_id];
    if (!group.extension)
        return 0;

    const auto& extension = *group.extension;
    constexpr std::size_t maximum = std::numeric_limits<std::size_t>::max();
    const std::size_t entries = extension.rho.size() + extension.alpha.size();
    std::size_t bytes = entries > maximum / sizeof(GroupElement)
        ? maximum
        : entries * sizeof(GroupElement);
    const auto add = [&](std::size_t value) {
        bytes = value > maximum - bytes ? maximum : bytes + value;
    };
    add(extension_data_bytes(groups, extension.N, visited));
    add(extension_data_bytes(groups, extension.Q, visited));
    return bytes;
}

} // namespace

GroupComplexity group_complexity(
    const FiniteGroups& groups,
    GroupId group_id)
{
    if (group_id >= groups.size())
        throw std::out_of_range("invalid group id");
    std::vector<std::optional<std::uint64_t>> cost_memo(groups.size());
    std::vector<std::optional<unsigned>> depth_memo(groups.size());
    std::unordered_set<GroupId> visited;
    return GroupComplexity{
        .extension_depth = extension_depth(groups, group_id, depth_memo),
        .recursive_cost = recursive_cost(groups, group_id, cost_memo),
        .extension_data_bytes = extension_data_bytes(
            groups, group_id, visited)};
}

bool prefer_cayley_table(
    const FiniteGroups& groups,
    GroupId group_id)
{
    if (group_id >= groups.size())
        throw std::out_of_range("invalid group id");
    if (groups[group_id].has_abelian_coordinates())
        return false;

    constexpr std::uint64_t small_table_order = 512;
    constexpr std::uint64_t maximum_automatic_table_bytes =
        64ull * 1024ull * 1024ull;
    constexpr std::size_t large_extension_data = 4 * 1024 * 1024;
    const std::uint64_t order = groups[group_id].order();
    if (order > maximum_automatic_table_bytes
            / sizeof(std::uint32_t) / order) {
        return false;
    }
    const GroupComplexity complexity = group_complexity(groups, group_id);
    return order <= small_table_order
        || complexity.extension_depth >= 2
        || complexity.recursive_cost >= 10
        || complexity.extension_data_bytes >= large_extension_data;
}

GroupDatabase load_group_database(const std::filesystem::path& json_file)
{
    std::ifstream input(json_file);
    if (!input)
        throw std::runtime_error("cannot open group database: " + json_file.string());
    std::ostringstream buffer;
    buffer << input.rdbuf();
    const Json root = JsonParser(buffer.str()).parse();
    if (member(root, "schema_version").number() != 1)
        throw std::runtime_error("unsupported group database schema");

    GroupDatabase database;
    const auto& records = member(root, "groups").array();
    database.groups.reserve(records.size());
    database.cayley_table_files.reserve(records.size());
    database.definition_hashes.reserve(records.size());

    for (const Json& record : records) {
        const std::string key = member(record, "key").string();
        if (database.ids.contains(key))
            throw std::runtime_error("duplicate group key: " + key);

        FiniteGroup group;
        if (const Json* factors = optional_member(record, "abelian")) {
            unsigned log_order = 0;
            for (const Json& entry : factors->array()) {
                const std::uint64_t bits = entry.number();
                if (bits == 0 || bits > 63 || log_order + bits > 63)
                    throw std::runtime_error("invalid cyclic factor in " + key);
                group.cyclic_factor_bits.push_back(static_cast<std::uint8_t>(bits));
                log_order += static_cast<unsigned>(bits);
            }
            group.log_order = static_cast<std::uint8_t>(log_order);
        }
        else {
            const Json& extension_record = member(record, "extension");
            const GroupId normal_id = resolve_id(
                database, member(extension_record, "N"));
            const GroupId quotient_id = resolve_id(
                database, member(extension_record, "Q"));
            const unsigned log_order = database.groups[normal_id].log_order
                + database.groups[quotient_id].log_order;
            if (log_order > 63)
                throw std::runtime_error("group is too large for packed coordinates");
            group.log_order = static_cast<std::uint8_t>(log_order);
            group.extension = FiniteGroup::Extension{
                .N = normal_id,
                .Q = quotient_id,
                .rho = make_rho(
                    member(extension_record, "rho"),
                    database.groups,
                    normal_id,
                    quotient_id),
                .alpha = make_alpha(
                    member(extension_record, "alpha"),
                    database.groups,
                    normal_id,
                    quotient_id)};
            validate_extension(database.groups, *group.extension);
        }

        const GroupId new_id = static_cast<GroupId>(database.groups.size());
        database.ids.emplace(key, new_id);
        database.groups.push_back(std::move(group));

        std::filesystem::path table_file;
        if (const Json* path = optional_member(record, "cayley_table")) {
            table_file = path->string();
            if (table_file.is_relative())
                table_file = json_file.parent_path() / table_file;
        }
        database.cayley_table_files.push_back(std::move(table_file));
        database.definition_hashes.push_back(
            definition_hash(database, database.groups.back()));
    }
    database.cayley_tables_.resize(database.groups.size());
    database.cayley_cache_states_.resize(
        database.groups.size(),
        GroupDatabase::CayleyCacheState::unknown);
    return database;
}

CayleyTable generate_cayley_table(
    const FiniteGroups& groups,
    const CayleyTables& available_tables,
    GroupId group_id)
{
    if (group_id >= groups.size() || available_tables.size() != groups.size())
        throw std::out_of_range("invalid group or table collection");
    if (!available_tables[group_id].empty())
        throw std::invalid_argument("target Cayley table must be empty");

    const std::uint64_t order = groups[group_id].order();
    if (order > std::numeric_limits<std::uint32_t>::max()
        || order > std::numeric_limits<std::size_t>::max() / order)
        throw std::overflow_error("Cayley table is too large");

    CayleyTable table(static_cast<std::size_t>(order * order));
    for (GroupElement lhs = 0; lhs < order; ++lhs) {
        for (GroupElement rhs = 0; rhs < order; ++rhs) {
            table[static_cast<std::size_t>(lhs * order + rhs)] =
                static_cast<std::uint32_t>(multiply(
                    groups, available_tables, group_id, lhs, rhs));
        }
    }
    return table;
}

CayleyTable load_or_generate_cayley_table(
    const GroupDatabase& database,
    const CayleyTables& available_tables,
    GroupId group_id,
    bool rebuild)
{
    if (group_id >= database.groups.size()
        || database.cayley_table_files.size() != database.groups.size()
        || database.definition_hashes.size() != database.groups.size())
        throw std::out_of_range("invalid database group id");

    const std::uint64_t order = database.groups[group_id].order();
    if (order > std::numeric_limits<std::uint32_t>::max()
        || order > std::numeric_limits<std::size_t>::max() / order)
        throw std::overflow_error("Cayley table is too large");
    const std::filesystem::path& file = database.cayley_table_files[group_id];
    if (!rebuild && !file.empty()) {
        if (auto table = read_table(
                file, order, database.definition_hashes[group_id]))
            return std::move(*table);
    }

    CayleyTable table = generate_cayley_table(
        database.groups, available_tables, group_id);
    write_table(file, order, database.definition_hashes[group_id], table);
    return table;
}

bool prepare_preferred_cayley_table(
    const GroupDatabase& database,
    CayleyTables& tables,
    GroupId group_id,
    bool rebuild)
{
    if (group_id >= database.groups.size()
        || tables.size() != database.groups.size())
        throw std::out_of_range("invalid group or table collection");
    if (!prefer_cayley_table(database.groups, group_id))
        return false;
    if (!rebuild && !tables[group_id].empty())
        return true;

    const FiniteGroup& group = database.groups[group_id];
    if (group.extension) {
        prepare_preferred_cayley_table(
            database, tables, group.extension->N, rebuild);
        if (group.extension->Q != group.extension->N) {
            prepare_preferred_cayley_table(
                database, tables, group.extension->Q, rebuild);
        }
    }

    CayleyTable previous = std::move(tables[group_id]);
    try {
        CayleyTable candidate = load_or_generate_cayley_table(
            database, tables, group_id, rebuild);
        tables[group_id] = std::move(candidate);
    }
    catch (...) {
        tables[group_id] = std::move(previous);
        throw;
    }
    return true;
}

bool GroupDatabase::prepare_preferred_cayley_table(
    GroupId group_id,
    bool rebuild) const
{
    if (group_id >= groups.size()
        || cayley_tables_.size() != groups.size()
        || cayley_cache_states_.size() != groups.size()) {
        throw std::out_of_range("invalid database group id");
    }

    CayleyCacheState& state = cayley_cache_states_[group_id];
    if (!rebuild) {
        if (state == CayleyCacheState::ready) {
            if (!cayley_tables_[group_id].empty())
                return true;
            state = CayleyCacheState::unknown;
        }
        if (state == CayleyCacheState::skipped)
            return false;
        if (!cayley_tables_[group_id].empty()) {
            state = CayleyCacheState::ready;
            return true;
        }
    }
    if (!prefer_cayley_table(groups, group_id)) {
        state = CayleyCacheState::skipped;
        return false;
    }

    const FiniteGroup& group = groups[group_id];
    if (group.extension) {
        prepare_preferred_cayley_table(group.extension->N, rebuild);
        if (group.extension->Q != group.extension->N)
            prepare_preferred_cayley_table(group.extension->Q, rebuild);
    }

    CayleyTable previous = std::move(cayley_tables_[group_id]);
    state = CayleyCacheState::unknown;
    try {
        CayleyTable candidate = load_or_generate_cayley_table(
            *this, cayley_tables_, group_id, rebuild);
        cayley_tables_[group_id] = std::move(candidate);
        state = CayleyCacheState::ready;
    }
    catch (...) {
        cayley_tables_[group_id] = std::move(previous);
        state = cayley_tables_[group_id].empty()
            ? CayleyCacheState::unknown
            : CayleyCacheState::ready;
        throw;
    }
    return true;
}

} // namespace morava
