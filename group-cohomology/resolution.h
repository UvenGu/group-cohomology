#pragma once

#include "lin_kG.h"

namespace morava {

using ResolutionId = std::uint32_t;

/* Entry n - 1 is the generator-image table of
   D_n : P_n -> P_{n-1}.  Thus resolution[n - 1].size() is the free rank
   of P_n; P_0 is implicitly the rank-one module kG. */
using FreeResolution = std::vector<FreeModuleMap>;

/************************ Resolution minimalization ************************/

/* One elementary cancellation of a unit entry in

       D_degree : P_degree -> P_{degree-1}.

   All indices refer to the bases immediately before this cancellation.  The
   two sparse correction elements use the compacted bases after cancellation. */
struct UnitCancellationStep
{
    std::size_t degree = 0;
    BasisIndex source_before = 0;
    BasisIndex target_before = 0;
    std::size_t source_rank_before = 0;
    std::size_t target_rank_before = 0;

    /* data[j] is the coefficient of the removed source generator in the
       inclusion of surviving source generator j. */
    FreeModuleElement source_lift_coefficients;

    /* Projection of the removed target generator to the surviving target
       basis. */
    FreeModuleElement target_projection;
};

struct MinimalizationResult
{
    FreeResolution differential;
    /* The already minimalized D_{f+1}.  It is the continuation state needed
       to extend an output through filtration f without reducing the old
       prefix again. */
    FreeModuleMap lookahead;
    std::vector<UnitCancellationStep> cancellations;
};

/* The input must contain one look-ahead differential beyond the requested
   output filtration.  It is passed by value so callers may choose between a
   copy and std::move. */
[[nodiscard]] MinimalizationResult minimalize_resolution(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    FreeResolution differential,
    std::size_t output_filtration);

/* Extend a previously minimalized prefix.  original_differential contains
   the Brown differential through output_filtration + 1; differential,
   lookahead, and cancellations are the state returned by the preceding
   minimalization and are updated in place. */
void extend_minimal_resolution(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group,
    const FreeResolution& original_differential,
    FreeResolution& differential,
    FreeModuleMap& lookahead,
    std::vector<UnitCancellationStep>& cancellations,
    std::size_t output_filtration);

[[nodiscard]] bool is_minimal_resolution(
    const FreeResolution& differential) noexcept;

/* Evaluates the composite comparison maps encoded by a cancellation log in
   nondecreasing differential degree.  Inclusion applies the relevant
   elementary maps in reverse order; projection applies them in cancellation
   order. */
class MinimalizationMapEvaluator
{
    const FiniteGroups& groups_;
    const CayleyTables& cayley_tables_;
    GroupId group_ = 0;
    const std::vector<UnitCancellationStep>& cancellations_;

public:
    MinimalizationMapEvaluator(
        const FiniteGroups& groups,
        const CayleyTables& cayley_tables,
        GroupId group,
        const std::vector<UnitCancellationStep>& cancellations);

    [[nodiscard]] FreeModuleElement include(
        std::size_t degree,
        const FreeModuleElement& minimal_element) const;

    [[nodiscard]] FreeModuleElement project(
        std::size_t degree,
        const FreeModuleElement& original_element) const;
};

/* The Brown bidegree and child-generator coordinates represented by one
   total free-generator index. */
struct BrownBasisAddress
{
    std::size_t vertical_degree = 0;
    std::size_t quotient_degree = 0;
    BasisIndex kernel_basis = 0;
    BasisIndex quotient_basis = 0;
};

/* A cyclic node is a leaf in the recursive resolution construction. */
struct CyclicResolutionConstruction
{
    GroupElement generator = FiniteGroup::identity();
};

/* The lightweight basis descriptor of a Brown total complex. */
struct BrownResolutionConstruction
{
    ResolutionId kernel = 0;
    ResolutionId quotient = 0;
};

/* A stored extension node contains both the final minimal differential and
   the Brown total from which it was obtained.  brown_differential retains one
   look-ahead degree and is reused when the requested filtration grows. */
struct ExtensionResolutionConstruction
{
    ResolutionId kernel = 0;
    ResolutionId quotient = 0;
    FreeResolution brown_differential;
    /* The reduced D_{f+1} accompanying a stored minimal prefix through f.
       Together with cancellations this is the incremental Gaussian-
       elimination state. */
    FreeModuleMap minimal_lookahead;
    std::vector<UnitCancellationStep> cancellations;

    [[nodiscard]] BrownResolutionConstruction brown() const noexcept
    {
        return BrownResolutionConstruction{kernel, quotient};
    }
};

using ResolutionConstruction = std::variant<
    CyclicResolutionConstruction,
    ExtensionResolutionConstruction>;

/* One stored minimal resolution.  Its group, construction kind, and child
   edges stay fixed.  At higher filtration its Brown differential and saved
   minimalization state are extended without changing its ResolutionId. */
struct ResolutionNode
{
    GroupId group = 0;
    FreeResolution differential;
    ResolutionConstruction construction;
};

/* Contiguous arena for the minimal-resolution DAG.  Every referenced child
   must be inserted before the extension node that refers to it. */
class ResolutionStore
{
    std::vector<ResolutionNode> nodes_;

public:

    [[nodiscard]] bool empty() const noexcept
    {
        return nodes_.empty();
    }

    [[nodiscard]] std::size_t size() const noexcept
    {
        return nodes_.size();
    }

    void reserve(std::size_t size)
    {
        nodes_.reserve(size);
    }

    [[nodiscard]] const ResolutionNode& at(ResolutionId id) const
    {
        return nodes_.at(static_cast<std::size_t>(id));
    }

    [[nodiscard]] ResolutionNode& at(ResolutionId id)
    {
        return nodes_.at(static_cast<std::size_t>(id));
    }

    [[nodiscard]] ResolutionId add(ResolutionNode node)
    {
        if (nodes_.size()
            >= static_cast<std::size_t>(
                std::numeric_limits<ResolutionId>::max())) {
            throw std::length_error("resolution store exhausted its ID space");
        }

        if (const auto* extension =
                std::get_if<ExtensionResolutionConstruction>(
                    &node.construction)) {
            if (static_cast<std::size_t>(extension->kernel) >= nodes_.size()
                || static_cast<std::size_t>(extension->quotient)
                    >= nodes_.size()) {
                throw std::invalid_argument(
                    "extension resolution refers to an unknown child");
            }
            if (node.differential.size()
                    == std::numeric_limits<std::size_t>::max()
                || extension->brown_differential.size()
                    < node.differential.size() + 1) {
                throw std::invalid_argument(
                    "stored Brown resolution lacks its look-ahead filtration");
            }
            if (nodes_[extension->kernel].differential.size()
                    < extension->brown_differential.size()
                || nodes_[extension->quotient].differential.size()
                    < extension->brown_differential.size()) {
                throw std::invalid_argument(
                    "extension child is shorter than the stored Brown resolution");
            }
            if (!is_minimal_resolution(node.differential)) {
                throw std::invalid_argument(
                    "minimal resolution contains a unit differential entry");
            }
            const std::size_t lookahead_target_rank =
                node.differential.empty()
                ? 1
                : node.differential.back().size();
            for (const FreeModuleElement& image :
                 extension->minimal_lookahead) {
                for (const auto& [basis, coefficient] : image.data) {
                    if (static_cast<std::size_t>(basis)
                            >= lookahead_target_rank) {
                        throw std::invalid_argument(
                            "minimal look-ahead has an invalid target basis");
                    }
                    if (!augmentation(coefficient).is_zero()) {
                        throw std::invalid_argument(
                            "minimal look-ahead contains a unit entry");
                    }
                }
            }
        }
        else if (!is_minimal_resolution(node.differential)) {
            throw std::invalid_argument(
                "cyclic resolution contains a unit differential entry");
        }

        const ResolutionId id =
            static_cast<ResolutionId>(nodes_.size());
        nodes_.push_back(std::move(node));
        return id;
    }
};

/* In-memory database of final minimal resolutions.  Each group has one stable
   ResolutionId; an extension's Brown total is construction data inside that
   same node rather than a second addressable resolution node. */
class ResolutionDatabase
{
    ResolutionStore store_;
    std::vector<std::optional<ResolutionId>> group_index_;

    friend class ResolutionBuilder;

public:
    explicit ResolutionDatabase(std::size_t group_count)
        : group_index_(group_count)
    {}

    explicit ResolutionDatabase(const GroupDatabase& groups)
        : ResolutionDatabase(groups.groups.size())
    {}

    [[nodiscard]] std::size_t group_count() const noexcept
    {
        return group_index_.size();
    }

    [[nodiscard]] std::size_t size() const noexcept
    {
        return store_.size();
    }

    [[nodiscard]] bool empty() const noexcept
    {
        return store_.empty();
    }

    /* Read-only arena access is sufficient for Brown basis calculations and
       homotopy evaluation.  Mutation goes through the database interface. */
    [[nodiscard]] const ResolutionStore& store() const noexcept
    {
        return store_;
    }

    [[nodiscard]] std::optional<ResolutionId> find(GroupId group) const
    {
        return group_index_.at(static_cast<std::size_t>(group));
    }

    /* A resolution through filtration f stores D_1, ..., D_f. */
    [[nodiscard]] bool contains_through(
        GroupId group,
        std::size_t filtration) const
    {
        const std::optional<ResolutionId> id = find(group);
        return id.has_value()
            && store_.at(*id).differential.size() >= filtration;
    }

    [[nodiscard]] const ResolutionNode& at(GroupId group) const
    {
        const std::optional<ResolutionId> id = find(group);
        if (!id)
            throw std::out_of_range("group has no stored resolution");
        return store_.at(*id);
    }

private:
    /* Only ResolutionBuilder may replace a stored prefix.  Keeping arbitrary
       mutation out of the public interface protects lazy homotopy caches. */
    [[nodiscard]] ResolutionNode& mutable_at(GroupId group)
    {
        const std::optional<ResolutionId> id = find(group);
        if (!id)
            throw std::out_of_range("group has no stored resolution");
        return store_.at(*id);
    }

    /* Insert only the first minimal node for a group.  Referenced child nodes
       must already be present in the arena. */
    [[nodiscard]] ResolutionId insert(ResolutionNode node)
    {
        if (node.group >= group_index_.size())
            throw std::out_of_range("invalid resolution group");

        std::optional<ResolutionId>& entry = group_index_[node.group];
        if (entry)
            throw std::invalid_argument(
                "group already has a stored resolution");

        const ResolutionId id = store_.add(std::move(node));
        entry = id;
        return id;
    }
};

/* The free rank of P_degree.  P_0 is implicit; for positive degree the
   rank is already encoded by the corresponding generator-image table. */
[[nodiscard]] inline std::size_t free_rank(
    const ResolutionNode& resolution,
    std::size_t degree)
{
    if (degree == 0)
        return 1;
    return resolution.differential.at(degree - 1).size();
}

/* The canonical order in total degree t is

       A_{t,0}, A_{t-1,1}, ..., A_{0,t},

   and inside A_{n,j} the quotient coordinate varies fastest.  Hence no
   persistent Brown layout table is required. */
[[nodiscard]] inline std::size_t brown_total_rank(
    const ResolutionStore& resolutions,
    const BrownResolutionConstruction& extension,
    std::size_t total_degree)
{
    const ResolutionNode& kernel = resolutions.at(extension.kernel);
    const ResolutionNode& quotient = resolutions.at(extension.quotient);
    std::size_t total_rank = 0;

    for (std::size_t quotient_degree = 0;
         quotient_degree <= total_degree;
         ++quotient_degree) {
        const std::size_t vertical_degree =
            total_degree - quotient_degree;
        const std::size_t kernel_rank =
            free_rank(kernel, vertical_degree);
        const std::size_t quotient_rank =
            free_rank(quotient, quotient_degree);

        if (kernel_rank != 0
            && quotient_rank
                > std::numeric_limits<std::size_t>::max() / kernel_rank) {
            throw std::length_error("Brown block rank overflow");
        }
        const std::size_t block_rank = kernel_rank * quotient_rank;
        if (block_rank
            > std::numeric_limits<std::size_t>::max() - total_rank) {
            throw std::length_error("Brown total rank overflow");
        }
        total_rank += block_rank;
    }
    return total_rank;
}

[[nodiscard]] inline BasisIndex encode_brown_basis(
    const ResolutionStore& resolutions,
    const BrownResolutionConstruction& extension,
    const BrownBasisAddress& address)
{
    const ResolutionNode& kernel = resolutions.at(extension.kernel);
    const ResolutionNode& quotient = resolutions.at(extension.quotient);
    const std::size_t total_degree =
        address.vertical_degree + address.quotient_degree;
    std::size_t offset = 0;

    for (std::size_t quotient_degree = 0;
         quotient_degree < address.quotient_degree;
         ++quotient_degree) {
        const std::size_t kernel_rank =
            free_rank(kernel, total_degree - quotient_degree);
        const std::size_t quotient_rank =
            free_rank(quotient, quotient_degree);
        if (kernel_rank != 0
            && quotient_rank
                > std::numeric_limits<std::size_t>::max() / kernel_rank) {
            throw std::length_error("Brown block rank overflow");
        }
        const std::size_t block_rank = kernel_rank * quotient_rank;
        if (block_rank
            > std::numeric_limits<std::size_t>::max() - offset) {
            throw std::length_error("Brown basis offset overflow");
        }
        offset += block_rank;
    }

    const std::size_t kernel_rank =
        free_rank(kernel, address.vertical_degree);
    const std::size_t quotient_rank =
        free_rank(quotient, address.quotient_degree);
    if (static_cast<std::size_t>(address.kernel_basis) >= kernel_rank
        || static_cast<std::size_t>(address.quotient_basis)
            >= quotient_rank) {
        throw std::out_of_range("invalid Brown basis address");
    }

    const std::size_t kernel_basis =
        static_cast<std::size_t>(address.kernel_basis);
    if (kernel_basis != 0
        && quotient_rank
            > std::numeric_limits<std::size_t>::max() / kernel_basis) {
        throw std::length_error("Brown local basis index overflow");
    }
    const std::size_t local =
        kernel_basis * quotient_rank + address.quotient_basis;
    if (local > std::numeric_limits<std::size_t>::max() - offset)
        throw std::length_error("Brown basis index overflow");

    const std::size_t encoded = offset + local;
    if (encoded
        > static_cast<std::size_t>(
            std::numeric_limits<BasisIndex>::max())) {
        throw std::length_error("Brown basis index exceeds BasisIndex");
    }
    return static_cast<BasisIndex>(encoded);
}

[[nodiscard]] inline BrownBasisAddress decode_brown_basis(
    const ResolutionStore& resolutions,
    const BrownResolutionConstruction& extension,
    std::size_t total_degree,
    BasisIndex basis)
{
    const ResolutionNode& kernel = resolutions.at(extension.kernel);
    const ResolutionNode& quotient = resolutions.at(extension.quotient);
    std::size_t local = static_cast<std::size_t>(basis);

    for (std::size_t quotient_degree = 0;
         quotient_degree <= total_degree;
         ++quotient_degree) {
        const std::size_t vertical_degree =
            total_degree - quotient_degree;
        const std::size_t kernel_rank =
            free_rank(kernel, vertical_degree);
        const std::size_t quotient_rank =
            free_rank(quotient, quotient_degree);
        if (kernel_rank != 0
            && quotient_rank
                > std::numeric_limits<std::size_t>::max() / kernel_rank) {
            throw std::length_error("Brown block rank overflow");
        }
        const std::size_t block_rank = kernel_rank * quotient_rank;

        if (local < block_rank) {
            return BrownBasisAddress{
                vertical_degree,
                quotient_degree,
                static_cast<BasisIndex>(local / quotient_rank),
                static_cast<BasisIndex>(local % quotient_rank)};
        }
        local -= block_rank;
    }
    throw std::out_of_range("Brown basis index is outside total degree");
}

/* In the rank-one periodic resolution of a nontrivial cyclic group,
   resolution[n - 1][0] is the image of the unique generator of P_n. */
[[nodiscard]] inline FreeResolution generate_cyclic_resolution(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    GroupId group_id,
    std::size_t cohomological_filtration)
{
    if (group_id >= groups.size()
        || cayley_tables.size() != groups.size())
        throw std::out_of_range("invalid group or table collection");
    if (groups[group_id].order() == 1)
        throw std::invalid_argument(
            "the trivial group has no positive minimal-resolution terms");

    const std::optional<GroupElement> generator = cyclic_generator(
        groups, cayley_tables, group_id);
    if (!generator)
        throw std::invalid_argument("group is not cyclic");

    const GroupAlgebra odd =
        GroupAlgebra::g_minus_one(*generator);
    const GroupAlgebra even =
        GroupAlgebra::norm(groups[group_id]);

    FreeResolution resolution;
    resolution.reserve(cohomological_filtration);
    for (std::size_t degree = 1;
         degree <= cohomological_filtration;
         ++degree) {
        FreeModuleMap differential;
        differential.emplace_back(
            BasisIndex{0},
            degree % 2 == 1 ? odd : even);
        resolution.push_back(std::move(differential));
    }
    return resolution;
}


/* Evaluates the underlying k-linear contracting homotopy without storing its
   values on every group-basis vector.  For an extension node it reuses the
   stored Brown differential and transfers the Brown homotopy through the
   cancellation maps.  One evaluator instance requires external
   synchronization if used from multiple threads. */
class HomotopyEvaluator
{
    struct CyclicCoordinateCache
    {
        /* exponent_by_element[g]=i and power_by_exponent[i]=u^i.  This is
           derived runtime data, not part of the stored cyclic resolution. */
        std::vector<GroupElement> exponent_by_element;
        std::vector<GroupElement> power_by_exponent;
    };

    const FiniteGroups& groups_;
    const CayleyTables& cayley_tables_;
    const ResolutionStore& resolutions_;
    mutable std::vector<std::vector<GroupElement>> inverse_rho_cache_;
    mutable std::vector<CyclicCoordinateCache> cyclic_coordinate_cache_;

    [[nodiscard]] FreeModuleElement apply_extension(
        const ResolutionNode& resolution,
        const ExtensionResolutionConstruction& construction,
        std::size_t degree,
        const FreeModuleElement& value) const;

    [[nodiscard]] FreeModuleElement apply_cyclic_basis(
        ResolutionId resolution_id,
        const ResolutionNode& resolution,
        const CyclicResolutionConstruction& construction,
        std::size_t degree,
        GroupElement group_element,
        BasisIndex free_generator) const
    {
        const FiniteGroup& group = groups_.at(resolution.group);
        if (group_element >= group.order())
            throw std::out_of_range("invalid group element");
        if (free_generator != BasisIndex{0})
            throw std::out_of_range("invalid cyclic free generator");

        if (static_cast<std::size_t>(resolution_id)
            >= cyclic_coordinate_cache_.size()) {
            cyclic_coordinate_cache_.resize(
                static_cast<std::size_t>(resolution_id) + 1);
        }
        CyclicCoordinateCache& cache =
            cyclic_coordinate_cache_[resolution_id];
        if (cache.exponent_by_element.empty()) {
            CyclicCoordinateCache candidate;
            candidate.exponent_by_element.assign(
                group.order(), group.order());
            candidate.power_by_exponent.reserve(group.order());
            GroupElement power = FiniteGroup::identity();
            for (GroupElement exponent = 0;
                 exponent < group.order();
                 ++exponent) {
                if (power >= group.order()
                    || candidate.exponent_by_element[power]
                        != group.order()) {
                    throw std::invalid_argument(
                        "the stored element does not generate the cyclic group");
                }
                candidate.exponent_by_element[power] = exponent;
                candidate.power_by_exponent.push_back(power);
                power = multiply(
                    groups_,
                    cayley_tables_,
                    resolution.group,
                    power,
                    construction.generator);
            }
            if (power != FiniteGroup::identity()) {
                throw std::invalid_argument(
                    "the stored element does not generate the cyclic group");
            }
            cache = std::move(candidate);
        }

        const GroupElement exponent =
            cache.exponent_by_element[group_element];
        if (exponent >= group.order()) {
            throw std::invalid_argument(
                "the stored element does not generate the cyclic group");
        }

        GroupAlgebra coefficient;
        if (degree % 2 == 0) {
            coefficient.data.reserve(static_cast<std::size_t>(exponent));
            for (GroupElement i = 0; i < exponent; ++i) {
                coefficient.data.append_unique_unsorted(
                    cache.power_by_exponent[static_cast<std::size_t>(i)],
                    F2n::one());
            }
            coefficient.data.sort_unique();
        }
        else if (exponent + 1 == group.order()) {
            coefficient = GroupAlgebra::unit();
        }
        return FreeModuleElement{BasisIndex{0}, std::move(coefficient)};
    }

    [[nodiscard]] FreeModuleElement apply_basis_unchecked(
        ResolutionId resolution_id,
        const ResolutionNode& resolution,
        std::size_t degree,
        GroupElement group_element,
        BasisIndex free_generator) const
    {
        if (const auto* cyclic =
                std::get_if<CyclicResolutionConstruction>(
                    &resolution.construction)) {
            return apply_cyclic_basis(
                resolution_id,
                resolution,
                *cyclic,
                degree,
                group_element,
                free_generator);
        }
        const FreeModuleElement value{
            free_generator,
            GroupAlgebra{group_element}};
        if (const auto* extension =
                std::get_if<ExtensionResolutionConstruction>(
                    &resolution.construction)) {
            return apply_extension(
                resolution, *extension, degree, value);
        }
        throw std::logic_error("unknown resolution construction");
    }

public:
    HomotopyEvaluator(
        const FiniteGroups& groups,
        const CayleyTables& cayley_tables,
        const ResolutionStore& resolutions)
        : groups_(groups),
          cayley_tables_(cayley_tables),
          resolutions_(resolutions),
          inverse_rho_cache_(groups.size())
    {
        if (cayley_tables_.size() != groups_.size())
            throw std::invalid_argument("group and Cayley-table counts differ");
    }

    /* Returns s_degree(g e_i) in P_{degree+1}. */
    [[nodiscard]] FreeModuleElement apply_basis(
        ResolutionId resolution_id,
        std::size_t degree,
        GroupElement group_element,
        BasisIndex free_generator) const
    {
        const ResolutionNode& resolution =
            resolutions_.at(resolution_id);
        if (resolution.group >= groups_.size())
            throw std::out_of_range("invalid resolution group");
        if (degree >= resolution.differential.size()) {
            throw std::out_of_range(
                "homotopy target lies beyond the stored filtration");
        }
        if (static_cast<std::size_t>(free_generator)
            >= free_rank(resolution, degree)) {
            throw std::out_of_range("invalid free generator");
        }
        return apply_basis_unchecked(
            resolution_id,
            resolution,
            degree,
            group_element,
            free_generator);
    }

    /* Extend s_degree from the group basis k-linearly, not kG-linearly. */
    [[nodiscard]] FreeModuleElement apply(
        ResolutionId resolution_id,
        std::size_t degree,
        const FreeModuleElement& value) const
    {
        const ResolutionNode& resolution =
            resolutions_.at(resolution_id);
        if (resolution.group >= groups_.size())
            throw std::out_of_range("invalid resolution group");
        if (degree >= resolution.differential.size()) {
            throw std::out_of_range(
                "homotopy target lies beyond the stored filtration");
        }
        const std::size_t source_rank = free_rank(resolution, degree);
        for (const auto& [free_generator, group_coefficient] : value.data) {
            (void)group_coefficient;
            if (static_cast<std::size_t>(free_generator) >= source_rank)
                throw std::out_of_range("invalid free generator");
        }

        if (const auto* extension =
                std::get_if<ExtensionResolutionConstruction>(
                    &resolution.construction)) {
            return apply_extension(
                resolution, *extension, degree, value);
        }

        FreeModuleElement result;
        for (const auto& [free_generator, group_coefficient] : value.data) {
            for (const auto& [group_element, field_coefficient] :
                 group_coefficient.data) {
                FreeModuleElement image = apply_basis_unchecked(
                    resolution_id,
                    resolution,
                    degree,
                    group_element,
                    free_generator);
                image *= field_coefficient;
                result += image;
            }
        }
        return result;
    }
};

/* A convenience view binding the unified evaluator to one stored minimal
   resolution ID. */
class MinimalHomotopyEvaluator
{
    const HomotopyEvaluator& homotopy_;
    ResolutionId minimal_resolution_ = 0;

public:
    MinimalHomotopyEvaluator(
        const HomotopyEvaluator& homotopy,
        ResolutionId minimal_resolution);

    /* Returns s_min,degree(g e_i) in the next minimal module. */
    [[nodiscard]] FreeModuleElement apply_basis(
        std::size_t degree,
        GroupElement group_element,
        BasisIndex free_generator) const;

    /* Extend s_min,degree from the group basis k-linearly. */
    [[nodiscard]] FreeModuleElement apply(
        std::size_t degree,
        const FreeModuleElement& value) const;
};

/* The columnwise homotopy induced from the kernel resolution.  Its values
   are evaluated on demand; inverse_rho_ is only a derived normal-form cache. */
class VerticalHomotopyEvaluator
{
    const FiniteGroups& groups_;
    const ResolutionStore& resolutions_;
    const HomotopyEvaluator& homotopy_;
    GroupId group_;
    BrownResolutionConstruction construction_;
    std::uint64_t kernel_order_ = 0;
    std::uint8_t kernel_log_order_ = 0;
    std::vector<GroupElement> owned_inverse_rho_;
    const std::vector<GroupElement>* inverse_rho_ = nullptr;

    [[nodiscard]] FreeModuleElement apply_basis_at_address(
        GroupElement group_element,
        const BrownBasisAddress& address) const;

public:
    VerticalHomotopyEvaluator(
        const FiniteGroups& groups,
        const ResolutionStore& resolutions,
        const HomotopyEvaluator& homotopy,
        GroupId group,
        BrownResolutionConstruction construction,
        std::vector<GroupElement>* inverse_rho_cache = nullptr);

    [[nodiscard]] FreeModuleElement apply_basis(
        std::size_t total_degree,
        GroupElement group_element,
        BasisIndex total_basis) const;

    [[nodiscard]] FreeModuleElement apply(
        std::size_t total_degree,
        const FreeModuleElement& element) const;

    /* The remaining two maps of the columnwise contraction.  The returned
       module element is over kQ for project_to_quotient and over kG for
       include_from_quotient. */
    [[nodiscard]] FreeModuleElement project_to_quotient(
        std::size_t total_degree,
        const FreeModuleElement& element) const;

    [[nodiscard]] FreeModuleElement include_from_quotient(
        std::size_t quotient_degree,
        const FreeModuleElement& element) const;
};

/* Apply delta = d_1 + d_2 + ... by selecting precisely those terms of D
   that strictly lower the Brown quotient degree. */
[[nodiscard]] FreeModuleElement apply_brown_perturbation(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    const ResolutionStore& resolutions,
    GroupId group,
    const BrownResolutionConstruction& construction,
    const FreeResolution& differential,
    std::size_t source_degree,
    const FreeModuleElement& element);

/* Constructs the total Brown differential.  Temporary d_r-components are
   retained only while one free generator is being processed. */
class BrownDifferentialBuilder
{
    const FiniteGroups& groups_;
    const CayleyTables& cayley_tables_;
    const ResolutionStore& resolutions_;
    GroupId group_;
    BrownResolutionConstruction construction_;
    const VerticalHomotopyEvaluator& vertical_homotopy_;

    [[nodiscard]] FreeModuleElement d0_on_generator(
        const BrownBasisAddress& source) const;

    [[nodiscard]] FreeModuleElement d1_on_row_zero(
        const BrownBasisAddress& source) const;

    [[nodiscard]] FreeModuleElement apply_component(
        const FreeResolution& differential,
        std::size_t source_degree,
        std::size_t r,
        const FreeModuleElement& element) const;

    [[nodiscard]] FreeModuleElement d1_on_generator(
        const FreeResolution& differential,
        std::size_t total_degree,
        const BrownBasisAddress& source,
        const FreeModuleElement& d0_image) const;

    [[nodiscard]] FreeModuleElement dr_on_generator(
        const FreeResolution& differential,
        std::size_t total_degree,
        const BrownBasisAddress& source,
        std::size_t r,
        const std::vector<FreeModuleElement>& components) const;

public:
    BrownDifferentialBuilder(
        const FiniteGroups& groups,
        const CayleyTables& cayley_tables,
        const ResolutionStore& resolutions,
        GroupId group,
        BrownResolutionConstruction construction,
        const VerticalHomotopyEvaluator& vertical_homotopy);

    [[nodiscard]] FreeResolution generate(
        std::size_t filtration) const;

    void extend(
        FreeResolution& differential,
        std::size_t filtration) const;
};

/* Recursive get-or-build entry point for the final minimal resolutions.
   Noncyclic groups retain and extend their Brown total complexes in the
   database. */
class ResolutionBuilder
{
    const GroupDatabase& groups_;
    const CayleyTables& cayley_tables_;
    ResolutionDatabase& resolutions_;
    std::vector<std::uint8_t> active_;
    HomotopyEvaluator homotopy_;

    [[nodiscard]] ResolutionId build(
        GroupId group,
        std::size_t filtration);

public:
    ResolutionBuilder(
        const GroupDatabase& groups,
        ResolutionDatabase& resolutions);

    [[nodiscard]] ResolutionId ensure(
        GroupId group,
        std::size_t filtration);

    [[nodiscard]] ResolutionId ensure(
        std::string_view group,
        std::size_t filtration);
};

} // namespace morava
