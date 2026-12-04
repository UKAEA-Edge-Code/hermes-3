#pragma once
#include "../include/component.hxx"
#include "../include/vantage_diagnostics.hxx"
#include "../include/vantage_dmplex.hxx"
#include "../include/vantage_sources.hxx"
#include "vantage_datatransfer.hxx"
#include "bout/bout.hxx"
#include "bout/petsclib.hxx"
#include <bout/bout_types.hxx>
#include <bout/field2d.hxx>
#include <memory>
#include <neso_particles.hpp>
#include <neso_rng_toolkit.hpp>
#include <reactions/reactions.hpp>
#include <vector>

using namespace NESO::Particles;
using namespace VANTAGE::Reactions;

BOUT_ENUM_CLASS(VantageCouplingMode, neutrals_only, one_way_coupling, two_way_coupling);

// Need to declare empty struct because the Monitor needs it and it must be
// before component construction as it has the monitor as a member.
// See https://bout-dev.readthedocs.io/en/latest/user_docs/time_integration.html#monitoring-the-simulation-output
// for more information on monitors.
struct Vantage;

/// @brief  Monitor to schedule kinetic iterations.
/// @param solver pointer to the solver.
/// @param time normalised sim time provided by BOUT++
/// @param iter current iteration number provided by BOUT++
/// @param nout number of outputs provided by BOUT++
class VantageMonitor : public Monitor {
public:
  explicit VantageMonitor(Vantage* vantage) : vantage(vantage) {}
  int call(Solver* solver, BoutReal time, int iter, int nout) override;

private:
  Vantage* vantage;
};

struct Vantage : public NamedComponent<Vantage> {
  Vantage(std::string name, Options& options, Solver* solver);

  ~Vantage(); // Destructor for VANTAGE related cleanup
  void finally(const Options& state) override;
  void transform_impl(GuardedOptions& state) override;
  void outputVars(Options& state) override;

  // Function with the kinetic loop.
  // time is the simulation time of the monitor call. Each call advances the
  // neutrals over [time, time + coupling_timestep].
  int advance_vantage(BoutReal time);
  // Initialisation that needs plasma data, called by the monitor at iteration 0.
  void initialise_from_plasma(BoutReal time);

  static constexpr auto type = "vantage";

private:
  bool test_mass_conservation;
  bool diagnose_vantage;
  bool linearisation_correction;
  BoutReal N_w;
  REAL dt; // VANTAGE step = coupling_timestep / nsteps
  // Time between VANTAGE calls. For now, set equal to the output timestep.
  BoutReal coupling_timestep;
  BoutReal charge;
  BoutReal AA; // mass
  BoutReal initial_neutral_density;
  int nsteps;
  int num_cells_owned; // Number of VANTAGE cells owned per rank

  int mpi_rank;    // Current rank ID
  Mesh* bout_mesh; // Pointer to the BOUT++ mesh object
  // Diagnostic variables on the kinetic mesh, for testing
  std::vector<REAL> neutral_density, total_density;
  std::vector<REAL> virtual_ion_density_kmsh;
  // Field2D for storing plasma data coming from the plasma mesh, that will be evaluated
  // on to the kinetic mesh, and then on to the particles themselves.
  Field2D Ne, Te;
  Field2D Ni, Ti;
  std::vector<Field2D> ion_velocity;
  // VANTAGE's own ion inventory, updated by Siz + Srec. Used only for the
  // mass conservation check and diagnostics, never sent to the particles.
  Field2D virtual_ion_density;
  // Total density source averaged over VANTAGE call
  Field2D S_vantage;
  // Recombination part of dS/dNi in each cell, averaged over the VANTAGE call
  Field2D dS_dNi;
  // Ion density VANTAGE used in its last call: the linearisation point
  Field2D Ni_vantage;
  // Integral of the Hermes-3 density source over plasma iterations
  Field3D intS_hermes;
  Field3D intS_hermes_previous;
  Field2D intS_difference;
  Field2D intS_vantage_change;
  Field2D intS_hermes_change;
  // a threshold density, for reactions between neutrals and the plasma
  REAL electron_density_threshold;
  BoutReal total_mass_initial, total_mass;
  std::string dmplex_filepath, vantage_dump_filepath,
      particle_data_filepath; // Path for output files
  // volumes of neso_mesh cells (from neso_mesh->dmh->get_cell_volume())
  // in a vector of size of Nx*Ny, where Nx and Ny are the number of local
  // x and y cells in the BOUT++ mesh (excluding guards)
  std::vector<REAL> neso_mesh_cell_volumes_on_plasma_mesh;

  // Physics
  BoutReal particle_time;      // Simulation time the neutrals have been advanced to
  std::string neutral_species; // Neutral species to simulate with VANTAGE
  std::string ion_species;
  // neutrals_only: no plasma read; one_way_coupling: plasma read-only;
  // two_way_coupling: VANTAGE sources also sent to the plasma
  VantageCouplingMode coupling_mode;
  bool linearise_sources;     // Whether Hermes-3 linearises S in Ni between VANTAGE calls
  BoutReal ion_density_floor; // density_floor of ion_species, as in evolve_density
  PetscLib petsc_lib; // Ensures PETSc is initialized for the lifetime of this component

  // DMPLex/VANTAGE stuff
  DM dm;
  std::shared_ptr<PetscInterface::DMPlexInterface> neso_mesh;
  std::shared_ptr<SYCLTarget> sycl_target;
  std::shared_ptr<PetscInterface::BoundaryInteraction2D> b2d;
  std::shared_ptr<PetscInterface::DMPlexProjectEvaluateDG> project_eval_dg0;
  std::shared_ptr<PetscInterface::DMPlexMeshCouplerDG0> mesh_coupler_dg0;
  std::vector<REAL> scalar_dof_kinetic_mesh;
  std::vector<PetscInt>
      kinetic_mesh_map; // variable for recording the map from serial to parallelised DMPlex cells in terms of a vector of integers
  VantageBasicMeshData basic_mesh_data;
  std::shared_ptr<H5Part> h5part;                  // HDF5 particle output object
  std::shared_ptr<ParticleGroup> A_particle_group; // Particle group for main neutrals
  std::shared_ptr<ParticleGroup> marker_group;     // Particle group for rec markers

  // Needed for Vantage::apply_boundary_conditions
  std::shared_ptr<BoundaryReflection> reflection; // Boundary reflection object
  void apply_boundary_conditions(ParticleSubGroupSharedPtr aa);

  std::shared_ptr<VantageDataTransfer> data_transfer; // Manager for VANTAGE data transfer
  std::unique_ptr<VantageDiagnosticsManager>
      diagnostics_manager; // Manager for VANTAGE diagnostics
  std::shared_ptr<VantageSourceManager>
      source_manager; // Manager for VANTAGE reaction sources
  // These classes don't have a default constructor so need to be initialised as a unique_ptr
  VantageMonitor monitor{this}; // Output monitor to schedule VANTAGE iterations

  std::unique_ptr<ReactionController> reaction_controller;
  std::unique_ptr<ReactionController> recombination_controller;
};

namespace {
RegisterComponent<Vantage> registercomponentvantage;
}

/**
 * @brief Function to calculate cell volumes.
 *
 * @param sycl_target SYCLTargetSharedPtr to use for communication.
 * @param mesh object.
 *
 */

/**
 * @brief Function to calculate particle positions and velocities from a Maxwellian.
 *
 * @param sycl_target SYCLTargetSharedPtr to use for communication.
 * @param mesh object.
 * @param particle_spec ParticleSpec to use for the returned ParticleSet.
 * @param npart_per_cell Number of particles to create per cell.
 * @param weight Weight to assign to each particle.
 * @param std_dev Standard deviation of the Maxwellian distribution to sample
 * velocities from.
 * @param species_id Integer to assign to the "INTERNAL_STATE" property of each
 * particle.
 */

template <size_t ndim>
inline ParticleSet
uniform_cellwise_maxwellian(SYCLTargetSharedPtr sycl_target,
                            std::shared_ptr<PetscInterface::DMPlexInterface> mesh,
                            const ParticleSpec& particle_spec, const int npart_per_cell,
                            const REAL& weight, const REAL& std_dev,
                            const INT& species_id) {

  const int rank = sycl_target->comm_pair.rank_parent;

  std::mt19937 rng_pos(static_cast<std::mt19937::result_type>(52234234 + rank));
  std::mt19937 rng_vel(static_cast<std::mt19937::result_type>(52234231 + rank));

  std::vector<std::vector<double>> positions;
  std::vector<int> cell_ids;
  PetscInterface::uniform_within_dmplex_cells(mesh, npart_per_cell, positions, cell_ids,
                                              &rng_pos);

  const int N = static_cast<int>(cell_ids.size());

  auto velocities = NESO::Particles::normal_distribution(N, ndim, 0.0, std_dev, rng_vel);

  ParticleSet maxwellian(N, particle_spec);

  for (int px = 0; px < N; px++) {
    std::size_t pxu = static_cast<std::size_t>(px);
    for (int dimx = 0; dimx < static_cast<int>(ndim); dimx++) {
      std::size_t dimxu = static_cast<std::size_t>(dimx);
      maxwellian[Sym<REAL>("POSITION")][px][dimx] = positions.at(dimxu).at(pxu);
      maxwellian[Sym<REAL>("VELOCITY")][px][dimx] = velocities.at(dimxu).at(pxu);
    }
    maxwellian[Sym<INT>("CELL_ID")][px][0] = cell_ids.at(pxu);
    maxwellian[Sym<INT>("ID")][px][0] = px;
    maxwellian[Sym<REAL>("WEIGHT")][px][0] = weight;
    maxwellian[Sym<INT>("INTERNAL_STATE")][px][0] = species_id;
  }

  return maxwellian;
}

/**
 * @brief create an RNG kernel to use for sampling velocity distributions
 * in recombination and charge exchange.
 */

inline auto get_uniform_rng_kernel(SYCLTargetSharedPtr sycl_target, std::size_t n_samples,
                                   std::uint64_t root_seed = 141351) {

  const int rank = sycl_target->comm_pair.rank_parent;

  std::uint64_t seed = NESO::RNGToolkit::create_seeds(
      static_cast<std::size_t>(sycl_target->comm_pair.size_parent),
      static_cast<std::size_t>(rank), root_seed);

  auto rng_normal = NESO::RNGToolkit::create_rng<REAL>(
      NESO::RNGToolkit::Distribution::Uniform<REAL>{
          NESO::RNGToolkit::Distribution::next_value(0.0), 1.0},
      seed, sycl_target->device, static_cast<std::size_t>(sycl_target->device_index));

  // Create an interface between NESO-RNG-Toolkit and NESO-Particles KernelRNG
  auto rng_interface =
      make_rng_generation_function<GenericDeviceRNGGenerationFunction, REAL>(
          [=](REAL* d_ptr, const std::size_t num_samples) -> int {
            return rng_normal->get_samples(d_ptr, num_samples);
          });

  auto rng_kernel =
      host_atomic_block_kernel_rng<REAL>(rng_interface, static_cast<int>(n_samples));

  return rng_kernel;
}
