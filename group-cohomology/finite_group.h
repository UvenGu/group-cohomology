#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

/************************ Finite fields F_{2^n} ************************/

/* Select the coefficient field once for the whole program.  To rebuild over
   another finite extension, change only this value. */
inline constexpr unsigned coefficient_field_degree = 2;
static_assert(
    1 <= coefficient_field_degree && coefficient_field_degree <= 4,
    "the coefficient field has only been specified in degrees 1 through 4");

inline constexpr std::array<std::uint8_t, 5> coefficient_field_moduli{
    0,
    0b11,    /* x + 1 */
    0b111,   /* x^2 + x + 1 */
    0b1011,  /* x^3 + x + 1 */
    0b10011  /* x^4 + x + 1 */
};
inline constexpr std::array<std::uint8_t, 5>
    coefficient_field_primitive_elements{
        0, 0b1, 0b10, 0b010, 0b0010};
inline constexpr std::array<std::uint32_t, 5> coefficient_field_ids{
    0,
    0x02010003,
    0x02020007,
    0x0203000b,
    0x02040013};

using f2n_word_t = std::uint8_t;

namespace f2n_detail {

inline constexpr std::size_t order =
    std::size_t{1} << coefficient_field_degree;
inline constexpr f2n_word_t mask =
    static_cast<f2n_word_t>(order - 1);
inline constexpr f2n_word_t top = static_cast<f2n_word_t>(
    f2n_word_t{1} << (coefficient_field_degree - 1));
inline constexpr f2n_word_t reduction = static_cast<f2n_word_t>(
    coefficient_field_moduli[coefficient_field_degree] & mask);

/* Reference carryless polynomial multiplication followed by reduction. */
constexpr f2n_word_t polynomial_multiply(
    f2n_word_t lhs, f2n_word_t rhs) noexcept
{
    using word_type = f2n_word_t;
    word_type x = static_cast<word_type>(lhs & mask);
    word_type y = static_cast<word_type>(rhs & mask);
    word_type result = 0;

    while (y != 0) {
        if ((y & word_type{1}) != 0)
            result = static_cast<word_type>(result ^ x);
        y = static_cast<word_type>(y >> 1);

        const bool carry = (x & top) != 0;
        x = static_cast<word_type>((x << 1) & mask);
        if (carry)
            x = static_cast<word_type>(x ^ reduction);
    }
    return static_cast<word_type>(result & mask);
}

constexpr auto make_multiplication_table() noexcept
{
    using word_type = f2n_word_t;
    constexpr std::size_t q = order;
    std::array<std::array<word_type, q>, q> table{};
    for (std::size_t a = 0; a < q; ++a)
        for (std::size_t b = 0; b < q; ++b)
            table[a][b] = polynomial_multiply(
                static_cast<word_type>(a), static_cast<word_type>(b));
    return table;
}

inline constexpr auto multiplication_table = make_multiplication_table();

constexpr auto make_inverse_table() noexcept
{
    using word_type = f2n_word_t;
    constexpr std::size_t q = order;
    std::array<word_type, q> table{};
    for (std::size_t a = 1; a < q; ++a) {
        for (std::size_t b = 1; b < q; ++b) {
            if (multiplication_table[a][b] == word_type{1}) {
                table[a] = static_cast<word_type>(b);
                break;
            }
        }
    }
    return table;
}

inline constexpr auto inverse_table = make_inverse_table();

constexpr auto make_frobenius_table() noexcept
{
    using word_type = f2n_word_t;
    constexpr std::size_t q = order;
    std::array<std::array<word_type, q>, coefficient_field_degree> table{};
    for (std::size_t a = 0; a < q; ++a) {
        word_type value = static_cast<word_type>(a);
        for (unsigned r = 0; r < coefficient_field_degree; ++r) {
            table[r][a] = value;
            value = multiplication_table[value][value];
        }
    }
    return table;
}

inline constexpr auto frobenius_table = make_frobenius_table();

constexpr bool primitive_element_is_valid() noexcept
{
    using word_type = f2n_word_t;
    constexpr std::size_t q = order;
    std::array<bool, q> seen{};
    word_type value = word_type{1};
    const word_type primitive =
        coefficient_field_primitive_elements[coefficient_field_degree];

    for (std::size_t i = 0; i < q - 1; ++i) {
        if (value == 0 || seen[value])
            return false;
        seen[value] = true;
        value = multiplication_table[value][primitive];
    }
    return value == word_type{1};
}

} // namespace f2n_detail

class F2n
{
public:
    static_assert(f2n_detail::primitive_element_is_valid(),
        "the selected primitive element does not generate the coefficient field");

    using value_type = f2n_word_t;
    static constexpr unsigned degree = coefficient_field_degree;
    static constexpr std::size_t order = f2n_detail::order;
    static constexpr std::uint32_t field_id =
        coefficient_field_ids[coefficient_field_degree];

private:
    value_type value_ = 0;

public:
    constexpr F2n() noexcept = default;

    /* Precondition: value < 2^N.  The argument is the polynomial-basis
       coefficient word, and the caller is responsible for preserving this
       mathematical invariant. */
    explicit constexpr F2n(value_type value) noexcept
        : value_(value)
    {}

    static constexpr F2n zero() noexcept { return F2n{}; }
    static constexpr F2n one() noexcept
    {
        return F2n(value_type{1});
    }

    constexpr bool is_zero() const noexcept { return value_ == 0; }
    explicit constexpr operator bool() const noexcept { return !is_zero(); }

    friend constexpr F2n operator+(F2n lhs, F2n rhs) noexcept
    {
        return F2n(static_cast<value_type>(lhs.value_ ^ rhs.value_));
    }
    friend constexpr F2n operator-(F2n lhs, F2n rhs) noexcept
    {
        return lhs + rhs;
    }
    friend constexpr F2n operator-(F2n value) noexcept { return value; }

    constexpr F2n& operator+=(F2n rhs) noexcept
    {
        value_ = static_cast<value_type>(value_ ^ rhs.value_);
        return *this;
    }
    constexpr F2n& operator-=(F2n rhs) noexcept { return *this += rhs; }

    friend constexpr F2n operator*(F2n lhs, F2n rhs) noexcept
    {
        return F2n(f2n_detail::multiplication_table[lhs.value_][rhs.value_]);
    }
    constexpr F2n& operator*=(F2n rhs) noexcept
    {
        value_ = f2n_detail::multiplication_table[value_][rhs.value_];
        return *this;
    }

    constexpr F2n inverse() const
    {
        if (is_zero())
            throw std::domain_error("zero has no inverse in F_{2^n}");
        return F2n(f2n_detail::inverse_table[value_]);
    }
    friend constexpr F2n operator/(F2n lhs, F2n rhs)
    {
        return lhs * rhs.inverse();
    }
    constexpr F2n& operator/=(F2n rhs)
    {
        return *this *= rhs.inverse();
    }

    constexpr F2n pow(std::uint64_t exponent) const noexcept
    {
        F2n base = *this;
        F2n result = one();
        while (exponent != 0) {
            if ((exponent & 1u) != 0)
                result *= base;
            exponent >>= 1;
            if (exponent != 0)
                base *= base;
        }
        return result;
    }

    constexpr F2n frobenius(unsigned power = 1) const noexcept
    {
        return F2n(
            f2n_detail::frobenius_table[
                power % coefficient_field_degree][value_]);
    }

    constexpr bool trace_to_f2() const noexcept
    {
        F2n sum = zero();
        F2n conjugate = *this;
        for (unsigned i = 0; i < coefficient_field_degree; ++i) {
            sum += conjugate;
            conjugate = conjugate.frobenius();
        }
        return sum.value_ != 0;
    }

    static constexpr F2n multiply_polynomial(F2n lhs, F2n rhs) noexcept
    {
        return F2n(f2n_detail::polynomial_multiply(lhs.value_, rhs.value_));
    }

    friend constexpr bool operator==(F2n lhs, F2n rhs) noexcept
    {
        return lhs.value_ == rhs.value_;
    }
    friend constexpr bool operator!=(F2n lhs, F2n rhs) noexcept
    {
        return !(lhs == rhs);
    }
};

/************************ Finite groups ************************/

namespace morava {

using GroupId = std::uint32_t;
using GroupElement = std::uint64_t;

struct FiniteGroup;
using FiniteGroups = std::vector<FiniteGroup>;
using CayleyTable = std::vector<std::uint32_t>;
using CayleyTables = std::vector<CayleyTable>;
using InverseTable = std::vector<std::uint32_t>;
using InverseTables = std::vector<InverseTable>;

struct FiniteGroup
{
    struct Extension
    {
        GroupId N = 0;
        GroupId Q = 0;

        /* rho[q * |N| + n] = s(q) n s(q)^(-1) in N. */
        std::vector<GroupElement> rho;

        /* alpha[q * |Q| + r] = s(q) s(r) s(qr)^(-1) in N. */
        std::vector<GroupElement> alpha;
    };

    /* The group order is 2^log_order. */
    std::uint8_t log_order = 0;

    /*
     * No extension means a product of cyclic 2-groups.  Each entry e
     * represents a factor C_{2^e}, packed from low to high bits.
     */
    std::vector<std::uint8_t> cyclic_factor_bits;

    /* N and Q may be any previously constructed finite groups. */
    std::optional<Extension> extension;

    [[nodiscard]] std::uint64_t order() const noexcept
    {
        return std::uint64_t{1} << log_order;
    }

    [[nodiscard]] bool has_abelian_coordinates() const noexcept
    {
        return !extension.has_value();
    }

    [[nodiscard]] static constexpr GroupElement identity() noexcept
    {
        return 0;
    }
};

/* External names and table locations live here, not in FiniteGroup. */
struct GroupDatabase
{
    enum class CayleyCacheState : std::uint8_t
    {
        unknown,
        skipped,
        ready
    };

    FiniteGroups groups;
    std::unordered_map<std::string, GroupId> ids;
    std::vector<std::filesystem::path> cayley_table_files;
    std::vector<std::uint64_t> definition_hashes;

private:
    /* Runtime multiplication tables belong to the group database rather
       than to a coefficient-field-specific resolution database.  The outer
       vectors are sized once while loading the database; builders may then
       fill individual entries without invalidating references to the table
       collection. */
    mutable CayleyTables cayley_tables_;
    mutable std::vector<CayleyCacheState> cayley_cache_states_;

    friend GroupDatabase load_group_database(
        const std::filesystem::path& json_file);

public:

    [[nodiscard]] GroupId id(std::string_view key) const;

    /* Prepare and retain the preferred table for group_id.  A false result
       means that the automatic size/complexity policy deliberately chose
       recursive multiplication.  This database is externally synchronized,
       like ResolutionBuilder and HomotopyEvaluator. */
    bool prepare_preferred_cayley_table(
        GroupId group_id,
        bool rebuild = false) const;

    [[nodiscard]] const CayleyTables& cayley_tables() const noexcept
    {
        return cayley_tables_;
    }

    [[nodiscard]] CayleyCacheState cayley_cache_state(
        GroupId group_id) const
    {
        return cayley_cache_states_.at(
            static_cast<std::size_t>(group_id));
    }
};

struct GroupComplexity
{
    unsigned extension_depth = 0;
    std::uint64_t recursive_cost = 1;
    std::size_t extension_data_bytes = 0;
};

[[nodiscard]] GroupComplexity group_complexity(
    const FiniteGroups& groups,
    GroupId group_id);

[[nodiscard]] bool prefer_cayley_table(
    const FiniteGroups& groups,
    GroupId group_id);

[[nodiscard]] GroupDatabase load_group_database(
    const std::filesystem::path& json_file);

[[nodiscard]] CayleyTable generate_cayley_table(
    const FiniteGroups& groups,
    const CayleyTables& available_tables,
    GroupId group_id);

[[nodiscard]] CayleyTable load_or_generate_cayley_table(
    const GroupDatabase& database,
    const CayleyTables& available_tables,
    GroupId group_id,
    bool rebuild = false);

bool prepare_preferred_cayley_table(
    const GroupDatabase& database,
    CayleyTables& tables,
    GroupId group_id,
    bool rebuild = false);

[[nodiscard]] inline bool is_abelian(
    const FiniteGroups& groups,
    GroupId group_id)
{
    const FiniteGroup& group = groups[group_id];
    if (group.has_abelian_coordinates())
        return true;

    const FiniteGroup::Extension& ext = *group.extension;
    if (!is_abelian(groups, ext.N) || !is_abelian(groups, ext.Q))
        return false;

    const std::uint64_t normal_order = groups[ext.N].order();
    const std::uint64_t quotient_order = groups[ext.Q].order();

    for (GroupElement q = 0; q < quotient_order; ++q) {
        for (GroupElement n = 0; n < normal_order; ++n) {
            if (ext.rho[static_cast<std::size_t>(q * normal_order + n)] != n)
                return false;
        }
    }

    for (GroupElement q = 0; q < quotient_order; ++q) {
        for (GroupElement r = q + 1; r < quotient_order; ++r) {
            const auto qr = static_cast<std::size_t>(
                q * quotient_order + r);
            const auto rq = static_cast<std::size_t>(
                r * quotient_order + q);
            if (ext.alpha[qr] != ext.alpha[rq])
                return false;
        }
    }
    return true;
}

[[nodiscard]] inline GroupElement multiply_abelian(
    const FiniteGroup& group,
    GroupElement lhs,
    GroupElement rhs) noexcept
{
    /* Every coordinate is a C2 factor. */
    if (group.cyclic_factor_bits.size() == group.log_order)
        return lhs ^ rhs;

    GroupElement result = 0;
    std::uint8_t shift = 0;
    for (const std::uint8_t bits : group.cyclic_factor_bits) {
        const GroupElement mask = (GroupElement{1} << bits) - 1;
        const GroupElement lhs_coordinate = (lhs >> shift) & mask;
        const GroupElement rhs_coordinate = (rhs >> shift) & mask;
        const GroupElement sum =
            (lhs_coordinate + rhs_coordinate) & mask;
        result |= sum << shift;
        shift = static_cast<std::uint8_t>(shift + bits);
    }
    return result;
}

[[nodiscard]] inline GroupElement multiply(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id,
    GroupElement lhs,
    GroupElement rhs)
{
    const FiniteGroup& group = groups[group_id];
    if (group.has_abelian_coordinates())
        return multiply_abelian(group, lhs, rhs);

    const CayleyTable& table = cayley_tables[group_id];
    if (!table.empty()) {
        const auto index = static_cast<std::size_t>(
            lhs * group.order() + rhs);
        return table[index];
    }

    const FiniteGroup::Extension& ext = *group.extension;
    const FiniteGroup& normal = groups[ext.N];
    const FiniteGroup& quotient = groups[ext.Q];

    const std::uint64_t normal_order = normal.order();
    const std::uint64_t quotient_order = quotient.order();

    const GroupElement n = lhs & (normal_order - 1);
    const GroupElement q = lhs >> normal.log_order;
    const GroupElement m = rhs & (normal_order - 1);
    const GroupElement r = rhs >> normal.log_order;

    const GroupElement rho_q_m = ext.rho[static_cast<std::size_t>(
        q * normal_order + m)];
    const GroupElement alpha_q_r = ext.alpha[static_cast<std::size_t>(
        q * quotient_order + r)];

    GroupElement normal_product = multiply(
        groups, cayley_tables, ext.N, n, rho_q_m);
    normal_product = multiply(
        groups, cayley_tables, ext.N, normal_product, alpha_q_r);

    const GroupElement quotient_product = multiply(
        groups, cayley_tables, ext.Q, q, r);

    return normal_product
        | (quotient_product << normal.log_order);
}

[[nodiscard]] inline std::optional<GroupElement> cyclic_generator(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id)
{
    if (group_id >= groups.size()
        || cayley_tables.size() != groups.size())
        throw std::out_of_range("invalid group or table collection");

    const FiniteGroup& group = groups[group_id];
    if (group.order() == 1)
        return FiniteGroup::identity();

    for (GroupElement candidate = 1;
         candidate < group.order();
         ++candidate) {
        GroupElement power = candidate;
        std::uint64_t generated = 1;
        while (power != FiniteGroup::identity()
            && generated < group.order()) {
            power = multiply(
                groups,
                cayley_tables,
                group_id,
                power,
                candidate);
            ++generated;
        }
        if (power == FiniteGroup::identity()
            && generated == group.order())
            return candidate;
    }
    return std::nullopt;
}

[[nodiscard]] inline bool is_cyclic(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id)
{
    return cyclic_generator(groups, cayley_tables, group_id).has_value();
}

[[nodiscard]] inline GroupElement inverse_abelian(
    const FiniteGroup& group,
    GroupElement value) noexcept
{
    if (group.cyclic_factor_bits.size() == group.log_order)
        return value;

    GroupElement result = 0;
    std::uint8_t shift = 0;
    for (const std::uint8_t bits : group.cyclic_factor_bits) {
        const GroupElement mask = (GroupElement{1} << bits) - 1;
        const GroupElement coordinate = (value >> shift) & mask;
        result |= ((GroupElement{0} - coordinate) & mask) << shift;
        shift = static_cast<std::uint8_t>(shift + bits);
    }
    return result;
}

[[nodiscard]] inline GroupElement inverse(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    const InverseTables& inverse_tables,
    GroupId group_id,
    GroupElement value)
{
    const FiniteGroup& group = groups[group_id];
    if (group.has_abelian_coordinates())
        return inverse_abelian(group, value);

    const InverseTable& table = inverse_tables[group_id];
    if (!table.empty())
        return table[static_cast<std::size_t>(value)];

    for (GroupElement candidate = 0; candidate < group.order(); ++candidate) {
        if (multiply(
                groups, cayley_tables, group_id, value, candidate)
            == FiniteGroup::identity())
            return candidate;
    }
    return FiniteGroup::identity();
}

/************************ Group algebras ************************/

/* Persistent resolution entries contain millions of very small sparse
   maps.  A node-based unordered_map pays for a bucket array and one heap
   allocation per term, which dominates both memory and traversal time.
   This compact map keeps keys sorted in one contiguous allocation.  Brown
   construction mostly handles maps with only a handful of coordinates, so
   binary search plus a short shift is cheaper than hashing here. */
template <class Key, class Value>
class SortedSparseMap
{
    using Storage = std::vector<std::pair<Key, Value>>;
    Storage entries_;

    template <class Iterator>
    [[nodiscard]] static Iterator lower_bound(
        Iterator first,
        Iterator last,
        const Key& key)
    {
        return std::lower_bound(
            first,
            last,
            key,
            [](const auto& entry, const Key& candidate) {
                return entry.first < candidate;
            });
    }

public:
    using value_type = typename Storage::value_type;
    using iterator = typename Storage::iterator;
    using const_iterator = typename Storage::const_iterator;

    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }

    [[nodiscard]] iterator begin() noexcept { return entries_.begin(); }
    [[nodiscard]] const_iterator begin() const noexcept
    {
        return entries_.begin();
    }
    [[nodiscard]] iterator end() noexcept { return entries_.end(); }
    [[nodiscard]] const_iterator end() const noexcept { return entries_.end(); }

    [[nodiscard]] iterator find(const Key& key)
    {
        iterator position = lower_bound(entries_.begin(), entries_.end(), key);
        return position != entries_.end() && position->first == key
            ? position
            : entries_.end();
    }

    [[nodiscard]] const_iterator find(const Key& key) const
    {
        const_iterator position = lower_bound(
            entries_.begin(), entries_.end(), key);
        return position != entries_.end() && position->first == key
            ? position
            : entries_.end();
    }

    void reserve(std::size_t size) { entries_.reserve(size); }
    void clear() noexcept { entries_.clear(); }
    void swap(SortedSparseMap& other) noexcept { entries_.swap(other.entries_); }

    template <class Mapped>
    std::pair<iterator, bool> try_emplace(Key key, Mapped&& value)
    {
        iterator position = lower_bound(entries_.begin(), entries_.end(), key);
        if (position != entries_.end() && position->first == key)
            return {position, false};
        position = entries_.emplace(
            position, key, std::forward<Mapped>(value));
        return {position, true};
    }

    template <class Mapped>
    std::pair<iterator, bool> emplace(Key key, Mapped&& value)
    {
        return try_emplace(key, std::forward<Mapped>(value));
    }

    iterator erase(iterator position) { return entries_.erase(position); }

    /* These two operations are for algorithms that have already proved
       their keys are unique.  Sorting once avoids repeated vector shifts
       when a group action produces a non-monotone permutation of G. */
    template <class Mapped>
    void append_unique_unsorted(Key key, Mapped&& value)
    {
        entries_.emplace_back(key, std::forward<Mapped>(value));
    }

    void sort_unique()
    {
        std::sort(
            entries_.begin(),
            entries_.end(),
            [](const value_type& lhs, const value_type& rhs) {
                return lhs.first < rhs.first;
            });
#ifndef NDEBUG
        if (std::adjacent_find(
                entries_.begin(),
                entries_.end(),
                [](const value_type& lhs, const value_type& rhs) {
                    return lhs.first == rhs.first;
                }) != entries_.end()) {
            throw std::logic_error("duplicate key in compact sparse map");
        }
#endif
    }
};

struct GroupAlgebra
{
    using Coefficient = F2n;
    using DataType = SortedSparseMap<GroupElement, Coefficient>;

    /* data[group_element] is its nonzero coefficient. */
    DataType data;

    GroupAlgebra() = default;

    explicit GroupAlgebra(GroupElement basis)
    {
        data.emplace(basis, Coefficient::one());
    }

    GroupAlgebra(GroupElement basis, Coefficient coefficient)
    {
        if (!coefficient.is_zero())
            data.emplace(basis, coefficient);
    }

    [[nodiscard]] static GroupAlgebra unit()
    {
        return GroupAlgebra{FiniteGroup::identity()};
    }

    [[nodiscard]] static GroupAlgebra g_minus_one(GroupElement generator)
    {
        GroupAlgebra result{generator};
        result.add_term(FiniteGroup::identity(), -Coefficient::one());
        return result;
    }

    [[nodiscard]] static GroupAlgebra norm(const FiniteGroup& group)
    {
        GroupAlgebra result;
        result.data.reserve(static_cast<std::size_t>(group.order()));
        for (GroupElement element = 0;
             element < group.order();
             ++element) {
            result.add_term(element, Coefficient::one());
        }
        return result;
    }

    [[nodiscard]] bool is_zero() const noexcept
    {
        return data.empty();
    }

    explicit operator bool() const noexcept
    {
        return !data.empty();
    }

    [[nodiscard]] std::size_t size() const noexcept
    {
        return data.size();
    }

    void add_term(GroupElement basis, Coefficient coefficient)
    {
        if (coefficient.is_zero())
            return;

        auto [it, inserted] = data.try_emplace(basis, coefficient);
        if (!inserted) {
            it->second += coefficient;
            if (it->second.is_zero())
                data.erase(it);
        }
    }

    GroupAlgebra& operator+=(const GroupAlgebra& rhs)
    {
        if (this == &rhs) {
            data.clear();
            return *this;
        }

        if (rhs.data.size() <= 2) {
            for (const auto& [basis, coefficient] : rhs.data)
                add_term(basis, coefficient);
            return *this;
        }

        GroupAlgebra merged;
        merged.data.reserve(data.size() + rhs.data.size());
        auto left = data.begin();
        auto right = rhs.data.begin();
        while (left != data.end() || right != rhs.data.end()) {
            if (right == rhs.data.end()
                || (left != data.end() && left->first < right->first)) {
                merged.data.append_unique_unsorted(
                    left->first, std::move(left->second));
                ++left;
            }
            else if (left == data.end() || right->first < left->first) {
                merged.data.append_unique_unsorted(
                    right->first, right->second);
                ++right;
            }
            else {
                Coefficient coefficient = left->second;
                coefficient += right->second;
                if (!coefficient.is_zero()) {
                    merged.data.append_unique_unsorted(
                        left->first, coefficient);
                }
                ++left;
                ++right;
            }
        }
        data.swap(merged.data);
        return *this;
    }

    friend GroupAlgebra operator+(
        GroupAlgebra lhs, const GroupAlgebra& rhs)
    {
        lhs += rhs;
        return lhs;
    }

    GroupAlgebra& operator*=(Coefficient scalar)
    {
        if (scalar.is_zero()) {
            data.clear();
            return *this;
        }
        for (auto& [basis, coefficient] : data) {
            (void)basis;
            coefficient *= scalar;
        }
        return *this;
    }

    friend GroupAlgebra operator*(
        GroupAlgebra value, Coefficient scalar)
    {
        value *= scalar;
        return value;
    }

    friend GroupAlgebra operator*(
        Coefficient scalar, GroupAlgebra value)
    {
        value *= scalar;
        return value;
    }
};

[[nodiscard]] F2n augmentation(
    const GroupAlgebra& value) noexcept;

/* A group-algebra element is a unit precisely when its augmentation is
   nonzero because kG is local for a finite 2-group in characteristic two. */
[[nodiscard]] GroupAlgebra inverse_unit(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    const GroupAlgebra& value);


[[nodiscard]] inline GroupAlgebra multiply(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id,
    const GroupAlgebra& lhs,
    const GroupAlgebra& rhs)
{
    GroupAlgebra result;
    if (lhs.is_zero() || rhs.is_zero())
        return result;

    const FiniteGroup& group = groups[group_id];
    const auto group_order = static_cast<std::size_t>(group.order());
    const CayleyTable& table = cayley_tables[group_id];
    const auto basis_product = [&](GroupElement left, GroupElement right) {
        if (!table.empty()) {
            return static_cast<GroupElement>(table[static_cast<std::size_t>(
                left * group.order() + right)]);
        }
        return multiply(
            groups, cayley_tables, group_id, left, right);
    };

    /* Multiplication by one group-basis term is a permutation of G, so no
       output keys can collide.  This is the dominant Brown-construction
       case and avoids the general cancellation path. */
    if (lhs.size() == 1) {
        const auto& [g, a] = *lhs.data.begin();
        result.data.reserve(rhs.size());
        for (const auto& [h, b] : rhs.data) {
            result.data.append_unique_unsorted(
                basis_product(g, h),
                a * b);
        }
        result.data.sort_unique();
        return result;
    }
    if (rhs.size() == 1) {
        const auto& [h, b] = *rhs.data.begin();
        result.data.reserve(lhs.size());
        for (const auto& [g, a] : lhs.data) {
            result.data.append_unique_unsorted(
                basis_product(g, h),
                a * b);
        }
        result.data.sort_unique();
        return result;
    }

    /* Group elements already form the natural dense index set.  A temporary
       coefficient array avoids hash nodes and emits the persistent result
       directly in sorted order. */
    std::vector<typename GroupAlgebra::Coefficient> accumulator(
        group_order);

    for (const auto& [g, a] : lhs.data) {
        for (const auto& [h, b] : rhs.data) {
            const GroupElement product = basis_product(g, h);
            accumulator[static_cast<std::size_t>(product)] += a * b;
        }
    }

    std::size_t result_bound = group_order;
    if (rhs.size() == 0
        || lhs.size() <= std::numeric_limits<std::size_t>::max()
                / rhs.size()) {
        result_bound = std::min(group_order, lhs.size() * rhs.size());
    }
    result.data.reserve(result_bound);
    for (GroupElement product = 0; product < group.order(); ++product) {
        const auto coefficient =
            accumulator[static_cast<std::size_t>(product)];
        if (!coefficient.is_zero()) {
            result.data.append_unique_unsorted(product, coefficient);
        }
    }
    return result;
}

[[nodiscard]] inline GroupAlgebra left_multiply_basis(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id,
    GroupElement basis,
    const GroupAlgebra& value)
{
    GroupAlgebra result;
    result.data.reserve(value.size());

    for (const auto& [g, coefficient] : value.data) {
        result.data.append_unique_unsorted(
            multiply(groups, cayley_tables, group_id, basis, g),
            coefficient);
    }
    result.data.sort_unique();
    return result;
}


} // namespace morava
