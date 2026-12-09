#include <neso_particles.hpp>
#include <reactions/reactions.hpp>

using namespace VANTAGE::Reactions;
using namespace NESO::Particles;

// taken from https://github.com/ExCALIBUR-NEPTUNE/PENKNIFE/blob/dev/src/ParticleSystems/Reactions.hpp
// at https://github.com/ExCALIBUR-NEPTUNE/PENKNIFE/commit/e93d4540a965c6de5b1f0b35a807315844e2f5bf
template <size_t ndim, size_t vdim>
std::shared_ptr<AbstractReaction> specular_reflection(SYCLTargetSharedPtr sycl_target,
                                                      Species reflected_species,
                                                      REAL rate);
