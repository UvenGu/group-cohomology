#pragma once

#include "finite_group.h"

namespace morava {

using BasisIndex = std::uint32_t;

/************************ Sparse linear algebra in characteristic two ************************/

/* The sparse linear algebra routines in this section draw on Weinan Lin's implementation. */

/* The coefficient-valued analogue of lina::int1d.  Terms are kept in
   increasing coordinate order, and the first nonzero coordinate is the
   leading coordinate.  Field is a characteristic-two field type such as
   F2n. */
template <class Field, class Index = BasisIndex>
class SparseFieldVector
{
public:
    using Scalar = Field;
    using IndexType = Index;
    using DataType = SortedSparseMap<Index, Field>;

private:
    DataType terms_;

public:
    SparseFieldVector() = default;

    SparseFieldVector(Index coordinate, Field coefficient)
    {
        if (!coefficient.is_zero())
            terms_.emplace(coordinate, std::move(coefficient));
    }

    [[nodiscard]] static SparseFieldVector standard_basis(
        std::size_t coordinate)
    {
        if (coordinate
            > static_cast<std::size_t>(
                std::numeric_limits<Index>::max())) {
            throw std::length_error(
                "linear-algebra coordinate exceeds its index type");
        }
        return SparseFieldVector{
            static_cast<Index>(coordinate), Field::one()};
    }

    [[nodiscard]] bool empty() const noexcept { return terms_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return terms_.size(); }
    void reserve(std::size_t size) { terms_.reserve(size); }

    [[nodiscard]] const DataType& terms() const noexcept { return terms_; }

    [[nodiscard]] Index lead() const
    {
        if (empty())
            throw std::logic_error("zero vector has no leading coordinate");
        return terms_.begin()->first;
    }

    [[nodiscard]] const Field& lead_coefficient() const
    {
        if (empty())
            throw std::logic_error("zero vector has no leading coefficient");
        return terms_.begin()->second;
    }

    [[nodiscard]] const Field* coefficient(Index coordinate) const
    {
        const auto position = terms_.find(coordinate);
        return position == terms_.end() ? nullptr : &position->second;
    }

    [[nodiscard]] bool contains(Index coordinate) const
    {
        return coefficient(coordinate) != nullptr;
    }

    /* Remove one coordinate from the ambient basis and renumber the
       coordinates above it.  The order of the sparse representation is
       unchanged, so this is linear in the number of stored terms and does
       not require rebuilding the vector. */
    void erase_and_compact(Index removed)
    {
        for (auto entry = terms_.begin(); entry != terms_.end();) {
            if (entry->first == removed) {
                entry = terms_.erase(entry);
                continue;
            }
            if (entry->first > removed)
                --entry->first;
            ++entry;
        }
    }

    void add_term(Index coordinate, Field coefficient)
    {
        if (coefficient.is_zero())
            return;
        auto [position, inserted] =
            terms_.try_emplace(coordinate, std::move(coefficient));
        if (!inserted) {
            position->second += coefficient;
            if (position->second.is_zero())
                terms_.erase(position);
        }
    }

    void scale(const Field& scalar)
    {
        if (scalar.is_zero()) {
            terms_.clear();
            return;
        }
        for (auto& [coordinate, coefficient] : terms_) {
            (void)coordinate;
            coefficient *= scalar;
        }
    }

    void add_scaled(const SparseFieldVector& rhs, const Field& scalar)
    {
        if (scalar.is_zero() || rhs.empty())
            return;
        if (this == &rhs) {
            Field self_scale = Field::one();
            self_scale += scalar;
            scale(self_scale);
            return;
        }

        SparseFieldVector merged;
        merged.terms_.reserve(size() + rhs.size());
        auto left = terms_.begin();
        auto right = rhs.terms_.begin();
        while (left != terms_.end() || right != rhs.terms_.end()) {
            if (right == rhs.terms_.end()
                || (left != terms_.end() && left->first < right->first)) {
                merged.terms_.append_unique_unsorted(
                    left->first, std::move(left->second));
                ++left;
            }
            else if (left == terms_.end() || right->first < left->first) {
                Field coefficient = scalar * right->second;
                if (!coefficient.is_zero()) {
                    merged.terms_.append_unique_unsorted(
                        right->first, std::move(coefficient));
                }
                ++right;
            }
            else {
                Field coefficient = std::move(left->second);
                coefficient += scalar * right->second;
                if (!coefficient.is_zero()) {
                    merged.terms_.append_unique_unsorted(
                        left->first, std::move(coefficient));
                }
                ++left;
                ++right;
            }
        }
        terms_.swap(merged.terms_);
    }

    SparseFieldVector& operator+=(const SparseFieldVector& rhs)
    {
        add_scaled(rhs, Field::one());
        return *this;
    }

    friend bool operator==(
        const SparseFieldVector& lhs,
        const SparseFieldVector& rhs)
    {
        if (lhs.size() != rhs.size())
            return false;
        auto left = lhs.terms_.begin();
        auto right = rhs.terms_.begin();
        for (; left != lhs.terms_.end(); ++left, ++right) {
            if (left->first != right->first
                || left->second != right->second) {
                return false;
            }
        }
        return true;
    }
};

namespace linear_algebra {

/* Eliminate target at pivot.lead().  Addition is subtraction because the
   coefficient field has characteristic two. */
template <class Vector>
void eliminate(
    Vector& target,
    const Vector& pivot)
{
    if (pivot.empty())
        throw std::invalid_argument("cannot eliminate with a zero pivot");

    const auto* target_coefficient = target.coefficient(pivot.lead());
    if (!target_coefficient)
        return;
    const auto multiplier =
        *target_coefficient / pivot.lead_coefficient();
    target.add_scaled(pivot, multiplier);
}

/* Apply the same elimination multiplier to a companion vector. */
template <class Vector>
void eliminate(
    Vector& target,
    const Vector& pivot,
    Vector& companion,
    const Vector& pivot_companion)
{
    if (pivot.empty())
        throw std::invalid_argument("cannot eliminate with a zero pivot");

    const auto* target_coefficient = target.coefficient(pivot.lead());
    if (!target_coefficient)
        return;
    const auto multiplier =
        *target_coefficient / pivot.lead_coefficient();
    target.add_scaled(pivot, multiplier);
    companion.add_scaled(pivot_companion, multiplier);
}

template <class Vector>
[[nodiscard]] Vector residue(
    std::span<const Vector> space,
    Vector value)
{
    for (const Vector& pivot : space) {
        if (value.contains(pivot.lead()))
            eliminate(value, pivot);
    }
    return value;
}

template <class Vector>
void add_to_space(std::vector<Vector>& space, Vector value)
{
    value = residue<Vector>(space, std::move(value));
    if (!value.empty())
        space.push_back(std::move(value));
}

template <class Vector>
struct LinearMapDecomposition
{
    /* f(preimages[i])=image[i]. */
    std::vector<Vector> image;
    std::vector<Vector> kernel;
    std::vector<Vector> preimages;

    [[nodiscard]] std::size_t rank() const noexcept
    {
        return image.size();
    }
};

template <class Vector>
[[nodiscard]] LinearMapDecomposition<Vector> set_linear_map(
    std::span<const Vector> source_vectors,
    std::span<const Vector> images)
{
    if (source_vectors.size() != images.size())
        throw std::invalid_argument("linear-map source and image sizes differ");

    LinearMapDecomposition<Vector> result;
    result.image.reserve(images.size());
    result.kernel.reserve(images.size());
    result.preimages.reserve(images.size());
    for (std::size_t i = 0; i < images.size(); ++i) {
        Vector source = source_vectors[i];
        Vector target = images[i];
        for (std::size_t j = 0; j < result.image.size(); ++j) {
            if (target.contains(result.image[j].lead())) {
                eliminate(
                    target,
                    result.image[j],
                    source,
                    result.preimages[j]);
            }
        }
        if (target.empty())
            add_to_space(result.kernel, std::move(source));
        else {
            result.image.push_back(std::move(target));
            result.preimages.push_back(std::move(source));
        }
    }
    return result;
}

template <class Vector>
[[nodiscard]] LinearMapDecomposition<Vector> set_linear_map(
    std::span<const Vector> images)
{
    std::vector<Vector> standard_basis;
    standard_basis.reserve(images.size());
    for (std::size_t i = 0; i < images.size(); ++i)
        standard_basis.push_back(Vector::standard_basis(i));
    return set_linear_map<Vector>(standard_basis, images);
}

template <class Vector>
[[nodiscard]] std::vector<Vector> get_space(
    std::span<const Vector> vectors)
{
    std::vector<Vector> result;
    result.reserve(vectors.size());
    for (Vector value : vectors)
        add_to_space(result, std::move(value));
    return result;
}

template <class Vector>
void simplify_space(std::span<Vector> space)
{
    for (std::size_t i = space.size(); i-- > 0;) {
        for (std::size_t j = 0; j < i; ++j) {
            if (space[j].contains(space[i].lead()))
                eliminate(space[j], space[i]);
        }
    }
}

template <class Vector>
void simplify_space(
    std::span<Vector> space,
    std::span<Vector> companions)
{
    if (space.size() != companions.size())
        throw std::invalid_argument("space and companion sizes differ");
    for (std::size_t i = space.size(); i-- > 0;) {
        for (std::size_t j = 0; j < i; ++j) {
            if (space[j].contains(space[i].lead())) {
                eliminate(
                    space[j], space[i], companions[j], companions[i]);
            }
        }
    }
}

template <class Vector>
[[nodiscard]] std::vector<typename Vector::IndexType> get_leads(
    std::span<const Vector> space)
{
    std::vector<typename Vector::IndexType> result;
    result.reserve(space.size());
    for (const Vector& value : space)
        result.push_back(value.lead());
    std::sort(result.begin(), result.end());
    return result;
}

template <class Vector>
[[nodiscard]] std::vector<Vector> quotient_space(
    std::span<const Vector> space,
    std::span<const Vector> subspace)
{
    if (subspace.size() > space.size())
        throw std::invalid_argument("subspace dimension exceeds space");
    const std::size_t quotient_dimension = space.size() - subspace.size();
    std::vector<Vector> quotient;
    quotient.reserve(quotient_dimension);
    for (const Vector& basis : space) {
        Vector value = residue<Vector>(subspace, basis);
        value = residue<Vector>(quotient, std::move(value));
        if (!value.empty())
            quotient.push_back(std::move(value));
        if (quotient.size() == quotient_dimension)
            break;
    }
    if (quotient.size() != quotient_dimension) {
        throw std::invalid_argument(
            "the second space is not a subspace of the first");
    }
    return quotient;
}

/* Evaluate the map space[i] -> images[i]. */
template <class Vector>
[[nodiscard]] Vector get_image(
    std::span<const Vector> space,
    std::span<const Vector> images,
    Vector value)
{
    if (space.size() != images.size())
        throw std::invalid_argument("linear-map basis and image sizes differ");
    Vector result;
    for (std::size_t i = 0; i < space.size() && !value.empty(); ++i) {
        if (value.contains(space[i].lead())) {
            eliminate(value, space[i], result, images[i]);
        }
    }
    if (!value.empty())
        throw std::invalid_argument("vector is outside the map domain");
    return result;
}

template <class Vector>
[[nodiscard]] Vector get_inverse_image(
    std::span<const Vector> space,
    Vector value)
{
    Vector result;
    for (std::size_t i = 0; i < space.size() && !value.empty(); ++i) {
        if (value.contains(space[i].lead())) {
            const Vector basis = Vector::standard_basis(i);
            eliminate(value, space[i], result, basis);
        }
    }
    if (!value.empty())
        throw std::invalid_argument("vector is outside the given space");
    return result;
}

} // namespace linear_algebra


/************************ Free kG-modules ************************/

/* An element of a finite-rank free left kG-module.  data[i] is the
   nonzero group-algebra coefficient of the chosen free generator e_i. */
struct FreeModuleElement
{
    using Scalar = F2n;
    using ModuleCoefficient = GroupAlgebra;
    using DataType = SortedSparseMap<BasisIndex, ModuleCoefficient>;

    DataType data;

    FreeModuleElement() = default;

    FreeModuleElement(BasisIndex basis, ModuleCoefficient coefficient)
    {
        if (!coefficient.is_zero())
            data.emplace(basis, std::move(coefficient));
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

    void reserve(std::size_t size)
    {
        data.reserve(size);
    }

    void clear() noexcept
    {
        data.clear();
    }

    /* Passing by value permits both copying and moving a coefficient. */
    void add_term(BasisIndex basis, ModuleCoefficient coefficient)
    {
        if (coefficient.is_zero())
            return;

        auto [it, inserted] =
            data.try_emplace(basis, std::move(coefficient));
        if (!inserted) {
            it->second += coefficient;
            if (it->second.is_zero())
                data.erase(it);
        }
    }

    FreeModuleElement& operator+=(const FreeModuleElement& rhs)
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

        FreeModuleElement merged;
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
                ModuleCoefficient coefficient = std::move(left->second);
                coefficient += right->second;
                if (!coefficient.is_zero()) {
                    merged.data.append_unique_unsorted(
                        left->first, std::move(coefficient));
                }
                ++left;
                ++right;
            }
        }
        data.swap(merged.data);
        return *this;
    }

    friend FreeModuleElement operator+(
        FreeModuleElement lhs, const FreeModuleElement& rhs)
    {
        lhs += rhs;
        return lhs;
    }

    FreeModuleElement& operator*=(Scalar scalar)
    {
        if (scalar.is_zero()) {
            data.clear();
            return *this;
        }

        for (auto& [basis, coefficient] : data) {
            (void)basis;
            for (auto& [group_element, field_coefficient] : coefficient.data) {
                (void)group_element;
                field_coefficient *= scalar;
            }
        }
        return *this;
    }

    friend FreeModuleElement operator*(
        FreeModuleElement value, Scalar scalar)
    {
        value *= scalar;
        return value;
    }

    friend FreeModuleElement operator*(
        Scalar scalar, FreeModuleElement value)
    {
        value *= scalar;
        return value;
    }
};

/* A kG-linear map is stored as the table of its values on the consecutive
   source generators e_0, ..., e_{r-1}. */
using FreeModuleMap = std::vector<FreeModuleElement>;

/* The left kG-action on a free-module element. */
[[nodiscard]] inline FreeModuleElement left_multiply(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id,
    const GroupAlgebra& scalar,
    const FreeModuleElement& value)
{
    FreeModuleElement result;
    if (scalar.is_zero() || value.is_zero())
        return result;

    result.reserve(value.size());
    for (const auto& [basis, coefficient] : value.data) {
        result.add_term(
            basis,
            multiply(
                groups,
                cayley_tables,
                group_id,
                scalar,
                coefficient));
    }
    return result;
}

/* target += scalar * value.  This is the kG-linear analogue of
   SparseFieldVector::add_scaled.  Scaling and sparse merging are fused so
   Gaussian elimination does not allocate a scaled temporary column and then
   allocate a second merged column. */
inline void add_left_multiple(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id,
    FreeModuleElement& target,
    const GroupAlgebra& scalar,
    const FreeModuleElement& value)
{
    if (scalar.is_zero() || value.is_zero())
        return;
    if (&target == &value) {
        const FreeModuleElement copy = value;
        add_left_multiple(
            groups,
            cayley_tables,
            group_id,
            target,
            scalar,
            copy);
        return;
    }

    FreeModuleElement merged;
    merged.reserve(target.size() + value.size());
    auto left = target.data.begin();
    auto right = value.data.begin();
    while (left != target.data.end() || right != value.data.end()) {
        if (right == value.data.end()
            || (left != target.data.end()
                && left->first < right->first)) {
            merged.data.append_unique_unsorted(
                left->first, std::move(left->second));
            ++left;
        }
        else if (left == target.data.end()
                 || right->first < left->first) {
            GroupAlgebra coefficient = multiply(
                groups,
                cayley_tables,
                group_id,
                scalar,
                right->second);
            if (!coefficient.is_zero()) {
                merged.data.append_unique_unsorted(
                    right->first, std::move(coefficient));
            }
            ++right;
        }
        else {
            GroupAlgebra coefficient = std::move(left->second);
            coefficient += multiply(
                groups,
                cayley_tables,
                group_id,
                scalar,
                right->second);
            if (!coefficient.is_zero()) {
                merged.data.append_unique_unsorted(
                    left->first, std::move(coefficient));
            }
            ++left;
            ++right;
        }
    }
    target.data.swap(merged.data);
}

/* The action of one group-basis element, used when evaluating a
   non-kG-linear homotopy on the underlying k-basis. */
[[nodiscard]] inline FreeModuleElement left_multiply_basis(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id,
    GroupElement scalar,
    const FreeModuleElement& value)
{
    FreeModuleElement result;
    if (value.is_zero())
        return result;

    result.reserve(value.size());
    for (const auto& [basis, coefficient] : value.data) {
        result.add_term(
            basis,
            left_multiply_basis(
                groups,
                cayley_tables,
                group_id,
                scalar,
                coefficient));
    }
    return result;
}

/* Apply a kG-linear map stored by its values on the source generators. */
[[nodiscard]] inline FreeModuleElement apply_free_module_map(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id,
    const FreeModuleMap& map,
    const FreeModuleElement& value)
{
    FreeModuleElement result;
    if (value.is_zero())
        return result;

    for (const auto& [source_basis, source_coefficient] : value.data) {
        const FreeModuleElement& image =
            map.at(static_cast<std::size_t>(source_basis));
        for (const auto& [target_basis, image_coefficient] : image.data) {
            result.add_term(
                target_basis,
                multiply(
                    groups,
                    cayley_tables,
                    group_id,
                    source_coefficient,
                    image_coefficient));
        }
    }
    return result;
}


} // namespace morava
