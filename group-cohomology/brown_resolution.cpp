#include "resolution.h"

namespace morava {

/************************ Induced vertical homotopy ************************/

VerticalHomotopyEvaluator::VerticalHomotopyEvaluator(
    const FiniteGroups& groups,
    const ResolutionStore& resolutions,
    const HomotopyEvaluator& homotopy,
    GroupId group,
    BrownResolutionConstruction construction,
    std::vector<GroupElement>* inverse_rho_cache)
    : groups_(groups),
      resolutions_(resolutions),
      homotopy_(homotopy),
      group_(group),
      construction_(construction)
{
    if (group_ >= groups_.size())
        throw std::out_of_range("invalid group");

    const FiniteGroup& group_data = groups_[group_];
    if (!group_data.extension)
        throw std::invalid_argument("Brown construction requires an extension");

    const FiniteGroup::Extension& extension = *group_data.extension;
    const ResolutionNode& kernel = resolutions_.at(construction_.kernel);
    const ResolutionNode& quotient =
        resolutions_.at(construction_.quotient);
    if (kernel.group != extension.N || quotient.group != extension.Q) {
        throw std::invalid_argument(
            "resolution children do not match the group extension");
    }

    const FiniteGroup& kernel_group = groups_[extension.N];
    const FiniteGroup& quotient_group = groups_[extension.Q];
    kernel_order_ = kernel_group.order();
    kernel_log_order_ = kernel_group.log_order;
    const std::uint64_t quotient_order = quotient_group.order();
    if (kernel_order_ != 0
        && quotient_order
            > std::numeric_limits<std::size_t>::max() / kernel_order_) {
        throw std::length_error("extension normal-form table is too large");
    }

    const std::size_t normal_form_count =
        static_cast<std::size_t>(kernel_order_ * quotient_order);
    if (extension.rho.size() != normal_form_count)
        throw std::invalid_argument("invalid extension action table");

    /* The packed group coordinate is h_left sigma(q), whereas induction
       over kH uses sigma(q) h_right.  Since

           h_left = phi_q(h_right),

       inverse_rho_[q,h_left] records h_right. */
    std::vector<GroupElement>& inverse = inverse_rho_cache
        ? *inverse_rho_cache
        : owned_inverse_rho_;
    if (!inverse.empty()) {
        if (inverse.size() != normal_form_count) {
            throw std::invalid_argument(
                "cached inverse action table has the wrong size");
        }
        inverse_rho_ = &inverse;
        return;
    }

    std::vector<GroupElement> candidate(normal_form_count, kernel_order_);
    for (GroupElement q = 0; q < quotient_order; ++q) {
        for (GroupElement h_right = 0;
             h_right < kernel_order_;
             ++h_right) {
            const std::size_t rho_index = static_cast<std::size_t>(
                q * kernel_order_ + h_right);
            const GroupElement h_left = extension.rho[rho_index];
            if (h_left >= kernel_order_)
                throw std::invalid_argument("invalid extension action value");

            GroupElement& inverse_value = candidate[static_cast<std::size_t>(
                q * kernel_order_ + h_left)];
            if (inverse_value != kernel_order_)
                throw std::invalid_argument("extension action is not injective");
            inverse_value = h_right;
        }
    }
    inverse.swap(candidate);
    inverse_rho_ = &inverse;
}

FreeModuleElement VerticalHomotopyEvaluator::apply_basis_at_address(
    GroupElement group_element,
    const BrownBasisAddress& address) const
{
    const FiniteGroup& group_data = groups_[group_];
    if (group_element >= group_data.order())
        throw std::out_of_range("invalid group element");

    const GroupElement h_left = group_element & (kernel_order_ - 1);
    const GroupElement q = group_element >> kernel_log_order_;
    const GroupElement h_right = inverse_rho_->at(
        static_cast<std::size_t>(q * kernel_order_ + h_left));

    const FreeModuleElement kernel_image = homotopy_.apply_basis(
        construction_.kernel,
        address.vertical_degree,
        h_right,
        address.kernel_basis);

    const FiniteGroup::Extension& extension = *group_data.extension;
    FreeModuleElement result;
    result.reserve(kernel_image.size());
    for (const auto& [kernel_basis, kernel_coefficient] :
         kernel_image.data) {
        GroupAlgebra induced_coefficient;
        induced_coefficient.data.reserve(kernel_coefficient.size());
        for (const auto& [x, coefficient] : kernel_coefficient.data) {
            if (x >= kernel_order_)
                throw std::out_of_range("invalid kernel group element");
            const GroupElement h_output = extension.rho.at(
                static_cast<std::size_t>(q * kernel_order_ + x));
            const GroupElement induced_group_element =
                h_output | (q << kernel_log_order_);
            induced_coefficient.add_term(
                induced_group_element,
                coefficient);
        }

        const BasisIndex target_basis = encode_brown_basis(
            resolutions_,
            construction_,
            BrownBasisAddress{
                address.vertical_degree + 1,
                address.quotient_degree,
                kernel_basis,
                address.quotient_basis});
        result.add_term(target_basis, std::move(induced_coefficient));
    }
    return result;
}

FreeModuleElement VerticalHomotopyEvaluator::apply_basis(
    std::size_t total_degree,
    GroupElement group_element,
    BasisIndex total_basis) const
{
    const BrownBasisAddress address = decode_brown_basis(
        resolutions_,
        construction_,
        total_degree,
        total_basis);
    return apply_basis_at_address(group_element, address);
}

FreeModuleElement VerticalHomotopyEvaluator::apply(
    std::size_t total_degree,
    const FreeModuleElement& element) const
{
    FreeModuleElement result;
    for (const auto& [total_basis, group_coefficient] : element.data) {
        const BrownBasisAddress address = decode_brown_basis(
            resolutions_,
            construction_,
            total_degree,
            total_basis);
        for (const auto& [group_element, field_coefficient] :
             group_coefficient.data) {
            FreeModuleElement image = apply_basis_at_address(
                group_element,
                address);
            image *= field_coefficient;
            result += image;
        }
    }
    return result;
}

FreeModuleElement VerticalHomotopyEvaluator::project_to_quotient(
    std::size_t total_degree,
    const FreeModuleElement& element) const
{
    const FiniteGroup& group_data = groups_[group_];
    FreeModuleElement result;

    for (const auto& [total_basis, group_coefficient] : element.data) {
        const BrownBasisAddress address = decode_brown_basis(
            resolutions_,
            construction_,
            total_degree,
            total_basis);
        if (address.vertical_degree != 0)
            continue;

        GroupAlgebra quotient_coefficient;
        quotient_coefficient.data.reserve(group_coefficient.size());
        for (const auto& [group_element, coefficient] :
             group_coefficient.data) {
            if (group_element >= group_data.order())
                throw std::out_of_range("invalid group element");
            quotient_coefficient.add_term(
                group_element >> kernel_log_order_,
                coefficient);
        }
        result.add_term(
            address.quotient_basis,
            std::move(quotient_coefficient));
    }
    return result;
}

FreeModuleElement VerticalHomotopyEvaluator::include_from_quotient(
    std::size_t quotient_degree,
    const FreeModuleElement& element) const
{
    const FiniteGroup::Extension& extension = *groups_[group_].extension;
    const std::uint64_t quotient_order = groups_[extension.Q].order();
    const ResolutionNode& quotient =
        resolutions_.at(construction_.quotient);
    const std::size_t quotient_rank = free_rank(quotient, quotient_degree);
    FreeModuleElement result;

    for (const auto& [quotient_basis, quotient_coefficient] : element.data) {
        if (static_cast<std::size_t>(quotient_basis) >= quotient_rank)
            throw std::out_of_range("invalid quotient free generator");

        GroupAlgebra induced_coefficient;
        induced_coefficient.data.reserve(quotient_coefficient.size());
        for (const auto& [q, coefficient] : quotient_coefficient.data) {
            if (q >= quotient_order)
                throw std::out_of_range("invalid quotient group element");
            induced_coefficient.add_term(
                q << kernel_log_order_,
                coefficient);
        }

        const BasisIndex total_basis = encode_brown_basis(
            resolutions_,
            construction_,
            BrownBasisAddress{
                0,
                quotient_degree,
                BasisIndex{0},
                quotient_basis});
        result.add_term(total_basis, std::move(induced_coefficient));
    }
    return result;
}

FreeModuleElement apply_brown_perturbation(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    const ResolutionStore& resolutions,
    GroupId group,
    const BrownResolutionConstruction& construction,
    const FreeResolution& differential,
    std::size_t source_degree,
    const FreeModuleElement& element)
{
    FreeModuleElement result;
    if (source_degree == 0 || element.is_zero())
        return result;

    if (group >= groups.size()
        || cayley_tables.size() != groups.size()) {
        throw std::out_of_range("invalid group or Cayley-table collection");
    }

    const FreeModuleMap& total_map =
        differential.at(source_degree - 1);
    for (const auto& [source_basis, source_coefficient] : element.data) {
        const BrownBasisAddress source = decode_brown_basis(
            resolutions,
            construction,
            source_degree,
            source_basis);
        const FreeModuleElement& total_image = total_map.at(
            static_cast<std::size_t>(source_basis));

        for (const auto& [target_basis, image_coefficient] :
             total_image.data) {
            const BrownBasisAddress target = decode_brown_basis(
                resolutions,
                construction,
                source_degree - 1,
                target_basis);
            if (target.quotient_degree >= source.quotient_degree)
                continue;

            result.add_term(
                target_basis,
                multiply(
                    groups,
                    cayley_tables,
                    group,
                    source_coefficient,
                    image_coefficient));
        }
    }
    return result;
}

FreeModuleElement HomotopyEvaluator::apply_extension(
    const ResolutionNode& resolution,
    const ExtensionResolutionConstruction& construction,
    std::size_t degree,
    const FreeModuleElement& value) const
{
    const BrownResolutionConstruction brown = construction.brown();
    const FreeResolution& brown_differential =
        construction.brown_differential;
    if (brown_differential.size() < degree + 1) {
        throw std::logic_error(
            "stored Brown resolution is shorter than the homotopy degree");
    }

    VerticalHomotopyEvaluator vertical(
        groups_,
        resolutions_,
        *this,
        resolution.group,
        brown,
        &inverse_rho_cache_.at(resolution.group));

    const MinimalizationMapEvaluator maps(
        groups_,
        cayley_tables_,
        resolution.group,
        construction.cancellations);
    const FreeModuleElement included = maps.include(degree, value);

    /* b = s_v(x) + i_v s_Q p_v(x). */
    FreeModuleElement term = vertical.apply(degree, included);
    const FreeModuleElement quotient_part =
        vertical.project_to_quotient(degree, included);
    if (!quotient_part.is_zero()) {
        const FreeModuleElement contracted_quotient = apply(
            construction.quotient,
            degree,
            quotient_part);
        term += vertical.include_from_quotient(
            degree + 1,
            contracted_quotient);
    }

    if (term.is_zero())
        return {};

    /* On A_{degree+1}, each s_v delta lowers the quotient degree at least
       once.  The largest quotient degree actually occurring in b is
       therefore the exact finite upper bound for the Neumann powers. */
    std::size_t max_quotient_degree = 0;
    for (const auto& [basis, coefficient] : term.data) {
        (void)coefficient;
        const BrownBasisAddress address = decode_brown_basis(
            resolutions_,
            brown,
            degree + 1,
            basis);
        max_quotient_degree = std::max(
            max_quotient_degree,
            address.quotient_degree);
    }

    FreeModuleElement result = term;
    for (std::size_t power = 1;
         power <= max_quotient_degree;
         ++power) {
        const FreeModuleElement perturbed = apply_brown_perturbation(
            groups_,
            cayley_tables_,
            resolutions_,
            resolution.group,
            brown,
            brown_differential,
            degree + 1,
            term);
        if (perturbed.is_zero())
            break;

        term = vertical.apply(degree, perturbed);
        if (term.is_zero())
            break;
        result += term;
    }
    return maps.project(degree + 1, result);
}

/************************ Brown total differential ************************/

BrownDifferentialBuilder::BrownDifferentialBuilder(
    const FiniteGroups& groups,
    const CayleyTables& cayley_tables,
    const ResolutionStore& resolutions,
    GroupId group,
    BrownResolutionConstruction construction,
    const VerticalHomotopyEvaluator& vertical_homotopy)
    : groups_(groups),
      cayley_tables_(cayley_tables),
      resolutions_(resolutions),
      group_(group),
      construction_(construction),
      vertical_homotopy_(vertical_homotopy)
{
    if (group_ >= groups_.size()
        || cayley_tables_.size() != groups_.size()) {
        throw std::out_of_range("invalid group or Cayley-table collection");
    }

    const FiniteGroup& group_data = groups_[group_];
    if (!group_data.extension)
        throw std::invalid_argument("Brown construction requires an extension");

    const FiniteGroup::Extension& extension = *group_data.extension;
    if (resolutions_.at(construction_.kernel).group != extension.N
        || resolutions_.at(construction_.quotient).group != extension.Q) {
        throw std::invalid_argument(
            "resolution children do not match the group extension");
    }
}

FreeModuleElement BrownDifferentialBuilder::d0_on_generator(
    const BrownBasisAddress& source) const
{
    FreeModuleElement result;
    if (source.vertical_degree == 0)
        return result;

    const ResolutionNode& kernel = resolutions_.at(construction_.kernel);
    const FreeModuleElement& kernel_image =
        kernel.differential.at(source.vertical_degree - 1).at(
            static_cast<std::size_t>(source.kernel_basis));
    result.reserve(kernel_image.size());
    for (const auto& [kernel_basis, coefficient] : kernel_image.data) {
        const BasisIndex target_basis = encode_brown_basis(
            resolutions_,
            construction_,
            BrownBasisAddress{
                source.vertical_degree - 1,
                source.quotient_degree,
                kernel_basis,
                source.quotient_basis});

        /* Kernel elements occupy the low packed coordinates of G, so the
           coefficient embeds without changing its group-element values. */
        result.add_term(target_basis, coefficient);
    }
    return result;
}

FreeModuleElement BrownDifferentialBuilder::d1_on_row_zero(
    const BrownBasisAddress& source) const
{
    FreeModuleElement result;
    if (source.vertical_degree != 0 || source.quotient_degree == 0)
        return result;

    const FiniteGroup::Extension& extension = *groups_[group_].extension;
    const std::uint8_t kernel_log_order = groups_[extension.N].log_order;
    const std::uint64_t quotient_order = groups_[extension.Q].order();
    const ResolutionNode& quotient =
        resolutions_.at(construction_.quotient);
    const FreeModuleElement& quotient_image =
        quotient.differential.at(source.quotient_degree - 1).at(
            static_cast<std::size_t>(source.quotient_basis));

    result.reserve(quotient_image.size());
    for (const auto& [quotient_basis, quotient_coefficient] :
         quotient_image.data) {
        GroupAlgebra lifted_coefficient;
        lifted_coefficient.data.reserve(quotient_coefficient.size());
        for (const auto& [q, coefficient] : quotient_coefficient.data) {
            if (q >= quotient_order)
                throw std::out_of_range("invalid quotient group element");
            lifted_coefficient.add_term(
                q << kernel_log_order,
                coefficient);
        }

        const BasisIndex target_basis = encode_brown_basis(
            resolutions_,
            construction_,
            BrownBasisAddress{
                0,
                source.quotient_degree - 1,
                BasisIndex{0},
                quotient_basis});
        result.add_term(target_basis, std::move(lifted_coefficient));
    }
    return result;
}

FreeModuleElement BrownDifferentialBuilder::apply_component(
    const FreeResolution& differential,
    std::size_t source_degree,
    std::size_t r,
    const FreeModuleElement& element) const
{
    FreeModuleElement result;
    if (source_degree == 0 || element.is_zero())
        return result;

    const FreeModuleMap& total_map =
        differential.at(source_degree - 1);
    for (const auto& [source_basis, source_coefficient] : element.data) {
        const BrownBasisAddress source_address = decode_brown_basis(
            resolutions_,
            construction_,
            source_degree,
            source_basis);

        /* Degree reason: d_r lowers the quotient degree by r. */
        if (r > source_address.quotient_degree)
            continue;
        const std::size_t target_quotient_degree =
            source_address.quotient_degree - r;

        const FreeModuleElement& total_image = total_map.at(
            static_cast<std::size_t>(source_basis));
        for (const auto& [target_basis, image_coefficient] :
             total_image.data) {
            const BrownBasisAddress target_address = decode_brown_basis(
                resolutions_,
                construction_,
                source_degree - 1,
                target_basis);
            if (target_address.quotient_degree
                != target_quotient_degree) {
                continue;
            }

            result.add_term(
                target_basis,
                multiply(
                    groups_,
                    cayley_tables_,
                    group_,
                    source_coefficient,
                    image_coefficient));
        }
    }
    return result;
}

FreeModuleElement BrownDifferentialBuilder::d1_on_generator(
    const FreeResolution& differential,
    std::size_t total_degree,
    const BrownBasisAddress& source,
    const FreeModuleElement& d0_image) const
{
    if (source.quotient_degree == 0)
        return {};
    if (source.vertical_degree == 0)
        return d1_on_row_zero(source);

    const FreeModuleElement boundary = apply_component(
        differential,
        total_degree - 1,
        1,
        d0_image);
    return vertical_homotopy_.apply(total_degree - 2, boundary);
}

FreeModuleElement BrownDifferentialBuilder::dr_on_generator(
    const FreeResolution& differential,
    std::size_t total_degree,
    const BrownBasisAddress& source,
    std::size_t r,
    const std::vector<FreeModuleElement>& components) const
{
    if (r < 2 || r > source.quotient_degree || r >= components.size())
        throw std::out_of_range("invalid Brown correction degree");

    /* R_r(e) = sum_{a=1}^{r-1} d_a d_{r-a}(e). */
    FreeModuleElement obstruction;
    for (std::size_t a = 1; a < r; ++a) {
        obstruction += apply_component(
            differential,
            total_degree - 1,
            a,
            components[r - a]);
    }

    /* In characteristic two, T_r = R_r + d_r d_0. */
    obstruction += apply_component(
        differential,
        total_degree - 1,
        r,
        components[0]);
    return vertical_homotopy_.apply(
        total_degree - 2,
        obstruction);
}

FreeResolution BrownDifferentialBuilder::generate(
    std::size_t filtration) const
{
    FreeResolution differential;
    extend(differential, filtration);
    return differential;
}

void BrownDifferentialBuilder::extend(
    FreeResolution& differential,
    std::size_t filtration) const
{
    if (differential.size() >= filtration)
        return;
    differential.reserve(filtration);

    for (std::size_t total_degree = differential.size() + 1;
         total_degree <= filtration;
         ++total_degree) {
        const std::size_t source_rank = brown_total_rank(
            resolutions_,
            construction_,
            total_degree);
        if (source_rank != 0
            && source_rank - 1
                > static_cast<std::size_t>(
                    std::numeric_limits<BasisIndex>::max())) {
            throw std::length_error("Brown free rank exceeds BasisIndex");
        }

        FreeModuleMap total_map(source_rank);
        for (std::size_t source_index = 0;
             source_index < source_rank;
             ++source_index) {
            const BasisIndex source_basis =
                static_cast<BasisIndex>(source_index);
            const BrownBasisAddress source = decode_brown_basis(
                resolutions_,
                construction_,
                total_degree,
                source_basis);

            /* d_r is zero for r > j because its target would have negative
               quotient degree.  Hence exactly j + 1 slots suffice. */
            const std::size_t max_r = source.quotient_degree;
            std::vector<FreeModuleElement> components(max_r + 1);
            components[0] = d0_on_generator(source);
            if (max_r >= 1) {
                components[1] = d1_on_generator(
                    differential,
                    total_degree,
                    source,
                    components[0]);
            }
            for (std::size_t r = 2; r <= max_r; ++r) {
                components[r] = dr_on_generator(
                    differential,
                    total_degree,
                    source,
                    r,
                    components);
            }

            FreeModuleElement total_image;
            for (FreeModuleElement& component : components) {
                for (auto& [target_basis, coefficient] : component.data)
                    total_image.add_term(target_basis, std::move(coefficient));
            }
            total_map[source_index] = std::move(total_image);
        }
        differential.push_back(std::move(total_map));
    }
}

} // namespace morava
