#include "resolution.h"

namespace morava {

namespace {

struct UnitPivot
{
    BasisIndex source = 0;
    BasisIndex target = 0;
};

using AugmentationVector = SparseFieldVector<F2n>;
using AugmentationMap = std::vector<AugmentationVector>;

[[nodiscard]] const GroupAlgebra* coefficient_at(
    const FreeModuleElement& element,
    BasisIndex basis)
{
    const auto position = element.data.find(basis);
    return position == element.data.end() ? nullptr : &position->second;
}

void erase_and_compact_coordinate(
    FreeModuleElement& element,
    BasisIndex removed)
{
    for (auto entry = element.data.begin();
         entry != element.data.end();) {
        if (entry->first == removed) {
            entry = element.data.erase(entry);
            continue;
        }
        if (entry->first > removed)
            --entry->first;
        ++entry;
    }
}

[[nodiscard]] std::size_t target_rank(
    const FreeResolution& differential,
    std::size_t degree)
{
    if (degree == 0 || degree > differential.size())
        throw std::out_of_range("invalid differential degree");
    return degree == 1 ? 1 : differential[degree - 2].size();
}

void validate_resolution_shape(const FreeResolution& differential)
{
    for (std::size_t degree = 1;
         degree <= differential.size();
         ++degree) {
        const std::size_t rank = target_rank(differential, degree);
        for (const FreeModuleElement& image : differential[degree - 1]) {
            for (const auto& [basis, coefficient] : image.data) {
                (void)coefficient;
                if (static_cast<std::size_t>(basis) >= rank) {
                    throw std::invalid_argument(
                        "differential contains an out-of-range target basis");
                }
            }
        }
    }
}

[[nodiscard]] AugmentationMap augmentation_map(
    const FreeModuleMap& map)
{
    AugmentationMap result;
    result.reserve(map.size());
    for (const FreeModuleElement& image : map) {
        AugmentationVector augmented_image;
        augmented_image.reserve(image.size());
        for (const auto& [target, coefficient] : image.data) {
            const F2n scalar = augmentation(coefficient);
            if (!scalar.is_zero())
                augmented_image.add_term(target, scalar);
        }
        result.push_back(std::move(augmented_image));
    }
    return result;
}

[[nodiscard]] std::optional<UnitPivot> find_unit_pivot(
    const AugmentationMap& map)
{
    for (std::size_t source = 0; source < map.size(); ++source) {
        if (map[source].empty())
            continue;
        if (source > static_cast<std::size_t>(
                std::numeric_limits<BasisIndex>::max())) {
            throw std::length_error("source rank exceeds BasisIndex");
        }
        return UnitPivot{
            static_cast<BasisIndex>(source), map[source].lead()};
    }
    return std::nullopt;
}

void cancel_augmentation_pivot(
    AugmentationMap& map,
    UnitPivot pivot)
{
    const std::size_t source = static_cast<std::size_t>(pivot.source);
    if (source >= map.size() || map[source].empty()
        || map[source].lead() != pivot.target) {
        throw std::logic_error("augmentation pivot is inconsistent");
    }

    const AugmentationVector& pivot_column = map[source];
    for (std::size_t other_source = 0;
         other_source < map.size();
         ++other_source) {
        if (other_source == source)
            continue;
        AugmentationVector& image = map[other_source];
        if (image.contains(pivot.target))
            linear_algebra::eliminate(image, pivot_column);
        image.erase_and_compact(pivot.target);
    }
    map.erase(map.begin() + static_cast<std::ptrdiff_t>(source));
}

[[nodiscard]] UnitCancellationStep cancel_unit_pivot(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    FreeResolution& differential,
    std::size_t degree,
    UnitPivot pivot)
{
    if (degree <= 1 || degree > differential.size())
        throw std::out_of_range("invalid cancellation degree");

    FreeModuleMap& map = differential[degree - 1];
    const std::size_t source = static_cast<std::size_t>(pivot.source);
    const std::size_t target = static_cast<std::size_t>(pivot.target);
    const std::size_t source_rank_before = map.size();
    const std::size_t target_rank_before = target_rank(differential, degree);
    if (source >= source_rank_before || target >= target_rank_before)
        throw std::out_of_range("invalid unit pivot");

    const GroupAlgebra* pivot_value = coefficient_at(
        map[source], pivot.target);
    if (!pivot_value || augmentation(*pivot_value).is_zero())
        throw std::invalid_argument("pivot is not a group-algebra unit");

    UnitCancellationStep step;
    step.degree = degree;
    step.source_before = pivot.source;
    step.target_before = pivot.target;
    step.source_rank_before = source_rank_before;
    step.target_rank_before = target_rank_before;
    const GroupAlgebra pivot_inverse = inverse_unit(
        groups, cayley_tables, group, *pivot_value);

    const FreeModuleElement& pivot_column = map[source];

    /* p(y) = sum_{i != y} u^{-1} a_{ix} f_i. */
    step.target_projection.reserve(pivot_column.size());
    for (const auto& [basis, coefficient] : pivot_column.data) {
        if (basis == pivot.target)
            continue;
        const BasisIndex compacted_basis = basis < pivot.target
            ? basis
            : static_cast<BasisIndex>(basis - 1);
        GroupAlgebra projected = multiply(
            groups,
            cayley_tables,
            group,
            pivot_inverse,
            coefficient);
        if (!projected.is_zero()) {
            step.target_projection.data.append_unique_unsorted(
                compacted_basis,
                std::move(projected));
        }
    }

    for (std::size_t other_source = 0;
         other_source < source_rank_before;
         ++other_source) {
        if (other_source == source)
            continue;

        FreeModuleElement& image = map[other_source];
        const GroupAlgebra* row_value_ptr = coefficient_at(
            image, pivot.target);
        if (row_value_ptr) {
            const GroupAlgebra row_factor = multiply(
                groups,
                cayley_tables,
                group,
                *row_value_ptr,
                pivot_inverse);
            const BasisIndex compacted_source = other_source < source
                ? static_cast<BasisIndex>(other_source)
                : static_cast<BasisIndex>(other_source - 1);
            step.source_lift_coefficients.data.append_unique_unsorted(
                compacted_source, row_factor);

            /* a'_{ij}=a_{ij}+a_{yj}u^{-1}a_{ix} in characteristic two. */
            add_left_multiple(
                groups,
                cayley_tables,
                group,
                image,
                row_factor,
                pivot_column);
        }
        erase_and_compact_coordinate(image, pivot.target);
    }

    /* The changed target basis replaces y by D(u^{-1}x), whose lower
       boundary is zero.  The changed source basis makes the x-coordinate of
       D_{degree+1} vanish by D^2=0. */
    differential[degree - 2].erase(
        differential[degree - 2].begin()
        + static_cast<std::ptrdiff_t>(target));
    if (degree < differential.size()) {
        for (FreeModuleElement& image : differential[degree])
            erase_and_compact_coordinate(image, pivot.source);
    }
    map.erase(map.begin() + static_cast<std::ptrdiff_t>(source));
    return step;
}

void cancel_units_in_degree(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    FreeResolution& differential,
    std::size_t degree,
    std::vector<UnitCancellationStep>& cancellations)
{
    AugmentationMap augmented =
        augmentation_map(differential.at(degree - 1));
    while (const std::optional<UnitPivot> pivot =
               find_unit_pivot(augmented)) {
        if (degree == 1) {
            throw std::invalid_argument(
                "D_1 has nonzero augmentation and would cancel P_0");
        }
        cancellations.push_back(cancel_unit_pivot(
            groups,
            cayley_tables,
            group,
            differential,
            degree,
            *pivot));
        cancel_augmentation_pivot(augmented, *pivot);
    }
}

[[nodiscard]] bool is_minimal_map(
    const FreeModuleMap& map) noexcept
{
    for (const FreeModuleElement& image : map) {
        for (const auto& [basis, coefficient] : image.data) {
            (void)basis;
            if (!augmentation(coefficient).is_zero())
                return false;
        }
    }
    return true;
}

[[nodiscard]] FreeModuleElement project_one_step(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    const UnitCancellationStep& step,
    std::size_t degree,
    FreeModuleElement element)
{
    if (degree != step.degree
        && (step.degree == 0 || degree != step.degree - 1))
        return element;

    if (degree == step.degree) {
        for (const auto& [basis, coefficient] : element.data) {
            (void)coefficient;
            if (static_cast<std::size_t>(basis)
                >= step.source_rank_before) {
                throw std::out_of_range(
                    "source element is outside cancellation basis");
            }
        }
        erase_and_compact_coordinate(element, step.source_before);
        return element;
    }

    for (const auto& [basis, coefficient] : element.data) {
        (void)coefficient;
        if (static_cast<std::size_t>(basis) >= step.target_rank_before) {
            throw std::out_of_range(
                "target element is outside cancellation basis");
        }
    }
    GroupAlgebra removed_coefficient;
    const auto removed = element.data.find(step.target_before);
    if (removed != element.data.end())
        removed_coefficient = std::move(removed->second);
    erase_and_compact_coordinate(element, step.target_before);
    if (!removed_coefficient.is_zero()) {
        element += left_multiply(
            groups,
            cayley_tables,
            group,
            removed_coefficient,
            step.target_projection);
    }
    return element;
}

[[nodiscard]] FreeModuleElement include_one_step(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    const UnitCancellationStep& step,
    std::size_t degree,
    FreeModuleElement element)
{
    if (degree != step.degree
        && (step.degree == 0 || degree != step.degree - 1))
        return element;

    if (step.degree != 0 && degree == step.degree - 1) {
        const std::size_t rank_after = step.target_rank_before - 1;
        for (auto& [basis, coefficient] : element.data) {
            (void)coefficient;
            if (static_cast<std::size_t>(basis) >= rank_after) {
                throw std::out_of_range(
                    "minimal target element is outside cancellation basis");
            }
            if (basis >= step.target_before)
                ++basis;
        }
        return element;
    }

    const std::size_t rank_after = step.source_rank_before - 1;
    GroupAlgebra removed_coefficient;
    for (const auto& [basis, coefficient] : element.data) {
        if (static_cast<std::size_t>(basis) >= rank_after) {
            throw std::out_of_range(
                "minimal source element is outside cancellation basis");
        }
        const GroupAlgebra* lift = coefficient_at(
            step.source_lift_coefficients, basis);
        if (lift) {
            GroupAlgebra contribution = multiply(
                groups,
                cayley_tables,
                group,
                coefficient,
                *lift);
            removed_coefficient += contribution;
        }
    }
    for (auto& [basis, coefficient] : element.data) {
        (void)coefficient;
        if (basis >= step.source_before)
            ++basis;
    }
    element.add_term(step.source_before, std::move(removed_coefficient));
    return element;
}

} // namespace

F2n augmentation(const GroupAlgebra& value) noexcept
{
    F2n result;
    for (const auto& [basis, coefficient] : value.data) {
        (void)basis;
        result += coefficient;
    }
    return result;
}

GroupAlgebra inverse_unit(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    const GroupAlgebra& value)
{
    if (group >= groups.size() || cayley_tables.size() != groups.size())
        throw std::out_of_range("invalid group or Cayley-table collection");

    const F2n scalar = augmentation(value);
    if (scalar.is_zero())
        throw std::invalid_argument("group-algebra element is not a unit");

    /* value=scalar*(1+r), r in the nilpotent augmentation ideal.  Since
       I^{|G|}=0, a power of two at least |G| bounds the geometric inverse.
       In characteristic two,

           (1+r)^{-1}=product_j (1+r^{2^j}). */
    const F2n scalar_inverse = scalar.inverse();
    GroupAlgebra radical = value;
    radical *= scalar_inverse;
    radical += GroupAlgebra::unit();

    GroupAlgebra result = GroupAlgebra::unit();
    GroupAlgebra power = std::move(radical);
    std::uint64_t span = 1;
    while (span < groups[group].order() && !power.is_zero()) {
        GroupAlgebra factor = GroupAlgebra::unit();
        factor += power;
        result = multiply(
            groups, cayley_tables, group, result, factor);
        power = multiply(
            groups, cayley_tables, group, power, power);
        span <<= 1;
    }
    result *= scalar_inverse;
    return result;
}

MinimalizationResult minimalize_resolution(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    FreeResolution differential,
    std::size_t output_filtration)
{
    if (group >= groups.size() || cayley_tables.size() != groups.size())
        throw std::out_of_range("invalid group or Cayley-table collection");
    if (output_filtration == std::numeric_limits<std::size_t>::max()
        || differential.size() < output_filtration + 1) {
        throw std::invalid_argument(
            "minimalization requires one look-ahead differential");
    }

    differential.resize(output_filtration + 1);
    validate_resolution_shape(differential);

    MinimalizationResult result;
    for (std::size_t degree = 1;
         degree <= output_filtration + 1;
         ++degree) {
        cancel_units_in_degree(
            groups,
            cayley_tables,
            group,
            differential,
            degree,
            result.cancellations);
    }

    result.lookahead = std::move(differential.back());
    differential.pop_back();
    if (!is_minimal_resolution(differential)
        || !is_minimal_map(result.lookahead)) {
        throw std::logic_error("unit cancellation did not produce a minimal complex");
    }
    result.differential = std::move(differential);
    return result;
}

void extend_minimal_resolution(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    const FreeResolution& original_differential,
    FreeResolution& differential,
    FreeModuleMap& lookahead,
    std::vector<UnitCancellationStep>& cancellations,
    std::size_t output_filtration)
{
    if (group >= groups.size() || cayley_tables.size() != groups.size())
        throw std::out_of_range("invalid group or Cayley-table collection");
    if (output_filtration == std::numeric_limits<std::size_t>::max()
        || original_differential.size() < output_filtration + 1) {
        throw std::invalid_argument(
            "incremental minimalization requires a Brown look-ahead");
    }

    const std::size_t old_filtration = differential.size();
    if (output_filtration < old_filtration) {
        throw std::invalid_argument(
            "incremental minimalization cannot shorten a resolution");
    }
    if (output_filtration == old_filtration)
        return;

    const std::size_t old_target_rank = old_filtration == 0
        ? 1
        : differential.back().size();
    for (const FreeModuleElement& image : lookahead) {
        for (const auto& [basis, coefficient] : image.data) {
            (void)coefficient;
            if (static_cast<std::size_t>(basis) >= old_target_rank) {
                throw std::invalid_argument(
                    "stored minimal look-ahead has an invalid target basis");
            }
        }
    }

    /* Move the stored state rather than copying the entire old prefix.  At
       this point working contains the already reduced maps through
       D_{old_filtration+1}. */
    FreeResolution working = std::move(differential);
    working.push_back(std::move(lookahead));

    for (std::size_t degree = old_filtration + 2;
         degree <= output_filtration + 1;
         ++degree) {
        FreeModuleMap next = original_differential.at(degree - 1);
        {
            const MinimalizationMapEvaluator maps(
                groups, cayley_tables, group, cancellations);
            for (FreeModuleElement& image : next) {
                image = maps.project(
                    degree - 1, std::move(image));
            }
        }
        working.push_back(std::move(next));
        cancel_units_in_degree(
            groups,
            cayley_tables,
            group,
            working,
            degree,
            cancellations);
    }

    lookahead = std::move(working.back());
    working.pop_back();
    differential = std::move(working);
    for (std::size_t index = old_filtration;
         index < differential.size();
         ++index) {
        if (is_minimal_map(differential[index]))
            continue;
        throw std::logic_error(
            "incremental unit cancellation produced a nonminimal complex");
    }
    if (!is_minimal_map(lookahead)) {
        throw std::logic_error(
            "incremental look-ahead contains a unit entry");
    }
}

bool is_minimal_resolution(
    const FreeResolution& differential) noexcept
{
    for (const FreeModuleMap& map : differential)
        if (!is_minimal_map(map))
            return false;
    return true;
}

MinimalizationMapEvaluator::MinimalizationMapEvaluator(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    const std::vector<UnitCancellationStep>& cancellations)
    : groups_(groups),
      cayley_tables_(cayley_tables),
      group_(group),
      cancellations_(cancellations)
{
    if (group_ >= groups_.size()
        || cayley_tables_.size() != groups_.size()) {
        throw std::out_of_range("invalid group or Cayley-table collection");
    }
}

FreeModuleElement MinimalizationMapEvaluator::include(
    std::size_t degree,
    const FreeModuleElement& minimal_element) const
{
    if (minimal_element.is_zero())
        return {};

    /* minimalize_resolution records cancellations in nondecreasing degree.
       Only steps cancelling P_degree or P_{degree+1} act on this module. */
    const auto first = std::lower_bound(
        cancellations_.begin(),
        cancellations_.end(),
        degree,
        [](const UnitCancellationStep& step, std::size_t value) {
            return step.degree < value;
        });
    const std::size_t last_degree =
        degree == std::numeric_limits<std::size_t>::max()
        ? degree
        : degree + 1;
    const auto last = std::upper_bound(
        first,
        cancellations_.end(),
        last_degree,
        [](std::size_t value, const UnitCancellationStep& step) {
            return value < step.degree;
        });

    FreeModuleElement result = minimal_element;
    for (auto step = std::make_reverse_iterator(last);
         step != std::make_reverse_iterator(first);
         ++step) {
        result = include_one_step(
            groups_,
            cayley_tables_,
            group_,
            *step,
            degree,
            std::move(result));
    }
    return result;
}

FreeModuleElement MinimalizationMapEvaluator::project(
    std::size_t degree,
    const FreeModuleElement& original_element) const
{
    if (original_element.is_zero())
        return {};

    const auto first = std::lower_bound(
        cancellations_.begin(),
        cancellations_.end(),
        degree,
        [](const UnitCancellationStep& step, std::size_t value) {
            return step.degree < value;
        });
    const std::size_t last_degree =
        degree == std::numeric_limits<std::size_t>::max()
        ? degree
        : degree + 1;
    const auto last = std::upper_bound(
        first,
        cancellations_.end(),
        last_degree,
        [](std::size_t value, const UnitCancellationStep& step) {
            return value < step.degree;
        });

    FreeModuleElement result = original_element;
    for (auto step = first; step != last; ++step) {
        result = project_one_step(
            groups_,
            cayley_tables_,
            group_,
            *step,
            degree,
            std::move(result));
    }
    return result;
}

MinimalHomotopyEvaluator::MinimalHomotopyEvaluator(
    const HomotopyEvaluator& homotopy,
    ResolutionId minimal_resolution)
    : homotopy_(homotopy),
      minimal_resolution_(minimal_resolution)
{
}

FreeModuleElement MinimalHomotopyEvaluator::apply_basis(
    std::size_t degree,
    GroupElement group_element,
    BasisIndex free_generator) const
{
    return homotopy_.apply_basis(
        minimal_resolution_,
        degree,
        group_element,
        free_generator);
}

FreeModuleElement MinimalHomotopyEvaluator::apply(
    std::size_t degree,
    const FreeModuleElement& value) const
{
    return homotopy_.apply(minimal_resolution_, degree, value);
}

} // namespace morava
