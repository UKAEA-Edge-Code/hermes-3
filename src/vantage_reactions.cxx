#include "../include/vantage_reactions.hxx"
#include <neso_particles.hpp>
#include <reactions/reactions.hpp>

using namespace VANTAGE::Reactions;
using namespace NESO::Particles;

// taken from https://github.com/ExCALIBUR-NEPTUNE/PENKNIFE/blob/dev/src/ParticleSystems/Reactions.cpp
// at https://github.com/ExCALIBUR-NEPTUNE/PENKNIFE/commit/e93d4540a965c6de5b1f0b35a807315844e2f5bf
template <size_t ndim, size_t vdim>
std::shared_ptr<AbstractReaction> specular_reflection(SYCLTargetSharedPtr sycl_target,
                                                      Species reflected_species,
                                                      REAL rate) {

  auto rate_data = FixedRateData(rate);

  PropertiesMap properties_map;
  properties_map[VANTAGE::Reactions::default_properties.source_momentum] =
      "SURFACE_MOMENTUM_SOURCE";
  properties_map[VANTAGE::Reactions::default_properties.source_energy] =
      "SURFACE_ENERGY_SOURCE";

  auto velocity_data = ExtractorData<ndim>(Sym<REAL>("VELOCITY"));
  auto specular_reflection = SpecularReflectionData<ndim>();
  auto pipeline = PipelineData(velocity_data, specular_reflection);
  auto reflection_kernels =
      LinearScatteringKernels<vdim>(reflected_species, properties_map);

  if constexpr (ndim == 2 && vdim == 3) {
    auto velocity_data_2 = ExtractorData<1>(Sym<REAL>("VELOCITY"), 2);
    auto concat = ConcatenatorData(pipeline, velocity_data_2);
    auto data_calculator = DataCalculator<decltype(concat)>(concat);

    auto reflection = std::make_shared<LinearReactionBase<
        1, FixedRateData, decltype(reflection_kernels), decltype(data_calculator)>>(
        sycl_target, reflected_species.get_id(),
        std::array<int, 1>{static_cast<int>(reflected_species.get_id())}, rate_data,
        reflection_kernels, data_calculator);
    return reflection;
  } else {
    auto data_calculator = DataCalculator<decltype(pipeline)>(pipeline);

    auto reflection = std::make_shared<LinearReactionBase<
        1, FixedRateData, decltype(reflection_kernels), decltype(data_calculator)>>(
        sycl_target, reflected_species.get_id(),
        std::array<int, 1>{static_cast<int>(reflected_species.get_id())}, rate_data,
        reflection_kernels, data_calculator);
    return reflection;
  }
}

template std::shared_ptr<AbstractReaction>
specular_reflection<2, 2>(SYCLTargetSharedPtr sycl_target, Species reflected_species,
                          REAL rate);
