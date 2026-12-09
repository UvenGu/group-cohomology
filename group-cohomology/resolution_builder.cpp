#include "resolution.h"

namespace morava {

ResolutionBuilder::ResolutionBuilder(
    const GroupDatabase& groups,
    ResolutionDatabase& resolutions)
    : groups_(groups),
      cayley_tables_(groups.cayley_tables()),
      resolutions_(resolutions),
      active_(groups.groups.size(), std::uint8_t{0}),
      homotopy_(groups.groups, cayley_tables_, resolutions.store())
{
    if (cayley_tables_.size() != groups_.groups.size()
        || resolutions_.group_count() != groups_.groups.size()) {
        throw std::invalid_argument(
            "group, Cayley-table, and resolution database sizes differ");
    }
}

ResolutionId ResolutionBuilder::ensure(
    GroupId group,
    std::size_t filtration)
{
    if (group >= groups_.groups.size())
        throw std::out_of_range("invalid group");
    if (resolutions_.contains_through(group, filtration))
        return *resolutions_.find(group);
    groups_.prepare_preferred_cayley_table(group);
    if (active_[group] != 0)
        throw std::logic_error("cycle in the resolution construction tree");

    active_[group] = 1;
    try {
        const ResolutionId result = build(group, filtration);
        active_[group] = 0;
        return result;
    }
    catch (...) {
        active_[group] = 0;
        throw;
    }
}

ResolutionId ResolutionBuilder::ensure(
    std::string_view group,
    std::size_t filtration)
{
    return ensure(groups_.id(group), filtration);
}

ResolutionId ResolutionBuilder::build(
    GroupId group,
    std::size_t filtration)
{
    const FiniteGroup& group_data = groups_.groups[group];
    const std::optional<ResolutionId> existing = resolutions_.find(group);

    std::optional<GroupElement> generator;
    if (existing) {
        if (const auto* cyclic =
                std::get_if<CyclicResolutionConstruction>(
                    &resolutions_.at(group).construction)) {
            generator = cyclic->generator;
        }
    }
    else {
        generator = cyclic_generator(
            groups_.groups,
            cayley_tables_,
            group);
    }
    if (generator) {
        if (existing) {
            ResolutionNode& node = resolutions_.mutable_at(group);
            const auto* old =
                std::get_if<CyclicResolutionConstruction>(
                    &node.construction);
            if (!old || old->generator != *generator) {
                throw std::logic_error(
                    "attempted to change a stored resolution construction");
            }

            if (group_data.order() == 1) {
                node.differential.resize(filtration);
                return *existing;
            }

            const GroupAlgebra odd =
                GroupAlgebra::g_minus_one(*generator);
            const GroupAlgebra even =
                GroupAlgebra::norm(group_data);
            node.differential.reserve(filtration);
            for (std::size_t degree = node.differential.size() + 1;
                 degree <= filtration;
                 ++degree) {
                FreeModuleMap map;
                map.emplace_back(
                    BasisIndex{0},
                    degree % 2 == 1 ? odd : even);
                node.differential.push_back(std::move(map));
            }
            return *existing;
        }

        FreeResolution differential;
        if (group_data.order() == 1) {
            /* P_0=k and P_n=0 for n>0.  Empty source tables retain the
               requested filtration while encoding zero positive ranks. */
            differential.resize(filtration);
        }
        else {
            differential = generate_cyclic_resolution(
                groups_.groups,
                cayley_tables_,
                group,
                filtration);
        }
        return resolutions_.insert(ResolutionNode{
            group,
            std::move(differential),
            CyclicResolutionConstruction{*generator}});
    }

    if (!group_data.extension) {
        throw std::invalid_argument(
            "noncyclic group has no extension construction");
    }
    if (filtration == std::numeric_limits<std::size_t>::max()) {
        throw std::length_error(
            "minimal filtration has no room for a Brown look-ahead");
    }

    const FiniteGroup::Extension& extension = *group_data.extension;
    const std::size_t child_filtration = filtration + 1;
    const ResolutionId kernel = ensure(extension.N, child_filtration);
    const ResolutionId quotient = ensure(extension.Q, child_filtration);
    const BrownResolutionConstruction brown{kernel, quotient};

    if (existing) {
        const ResolutionNode& node = resolutions_.at(group);
        const auto* old =
            std::get_if<ExtensionResolutionConstruction>(
                &node.construction);
        if (!old || old->kernel != brown.kernel
            || old->quotient != brown.quotient) {
            throw std::logic_error(
                "attempted to change a stored resolution construction");
        }
    }

    const VerticalHomotopyEvaluator vertical_homotopy(
        groups_.groups,
        resolutions_.store(),
        homotopy_,
        group,
        brown);
    const BrownDifferentialBuilder builder(
        groups_.groups,
        cayley_tables_,
        resolutions_.store(),
        group,
        brown,
        vertical_homotopy);

    if (existing) {
        ResolutionNode& node = resolutions_.mutable_at(group);
        auto* construction =
            std::get_if<ExtensionResolutionConstruction>(
                &node.construction);
        if (!construction)
            throw std::logic_error("stored extension changed construction");

        builder.extend(
            construction->brown_differential,
            filtration + 1);
        extend_minimal_resolution(
            groups_.groups,
            cayley_tables_,
            group,
            construction->brown_differential,
            node.differential,
            construction->minimal_lookahead,
            construction->cancellations,
            filtration);
        return *existing;
    }

    FreeResolution brown_differential = builder.generate(filtration + 1);
    MinimalizationResult result = minimalize_resolution(
        groups_.groups,
        cayley_tables_,
        group,
        brown_differential,
        filtration);
    return resolutions_.insert(ResolutionNode{
        group,
        std::move(result.differential),
        ExtensionResolutionConstruction{
            .kernel = kernel,
            .quotient = quotient,
            .brown_differential = std::move(brown_differential),
            .minimal_lookahead = std::move(result.lookahead),
            .cancellations = std::move(result.cancellations)}});
}

} // namespace morava
