#include "bout/bout.hxx"
#include "bout/bout_types.hxx"
#include "bout/field2d.hxx"
#include "bout/output.hxx"
#include "bout/petsclib.hxx"
#include <bout/assert.hxx>
#include <bout/constants.hxx>
#include <bout/field_factory.hxx>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fmt/core.h>
#include <iostream>
#include <map>
#include <memory>
#include <neso_particles.hpp>
#include <neso_particles/compute_target.hpp>
#include <neso_particles/containers/cell_data.hpp>
#include <neso_particles/external_interfaces/petsc/petsc_interface.hpp>
#include <neso_particles/external_interfaces/vtk/vtk.hpp>
#include <neso_particles/typedefs.hpp>
#include <netcdf>
#include <petscsystypes.h>
#include <petscviewerhdf5.h>
#include <reactions_lib/common_transformations.hpp>
#include <reactions_lib/transformation_wrapper.hpp>
#include <string>
#include <vector>
// for reactions integration
#include "../include/amjuel_data.hxx"
#include "../include/component.hxx"
#include "../include/vantage.hxx"
#include "../include/vantage_datatransfer.hxx"
#include "../include/vantage_diagnostics.hxx"
#include "../include/vantage_dmplex.hxx"
#include "../include/vantage_helperfunctions.hxx"
#include <reactions/reactions.hpp>

#ifndef NESO_PARTICLES_PETSC
static_assert(false, "NESO-Particles was installed without PETSc support.");
#else

using namespace NESO::Particles;
using namespace VANTAGE::Reactions;

template <typename T, typename U>
inline void ASSERT_EQ(T t, U u) {
  NESOASSERT(t == u, "A check failed.");
}

// Helper function to convert AMJUEL rate from Hermes-3 to Reactions format
// Hermes-3: vector of vectors of BoutReal
// Reactions: array of REAL
std::array<std::array<REAL, 9>, 9>
convert_amjuel_format(const std::vector<std::vector<BoutReal>>& coeffs) {
  std::array<std::array<REAL, 9>, 9> out{};

  for (std::size_t i = 0; i < 9; ++i) {
    for (std::size_t j = 0; j < 9; ++j) {
      out[i][j] = static_cast<REAL>(coeffs[i][j]);
    }
  }

  return out;
}

// Make path for any output file
std::string make_output_path(const std::string& filename, Options& alloptions) {
  std::string output_dir = alloptions["restart_files"]["path"].withDefault(
      alloptions["datadir"].withDefault<std::string>("data"));
  return fmt::format("{}/{}", output_dir, filename);
}

void set_initial_particle_weights(
    BoutReal& initial_neutral_density, std::shared_ptr<ParticleGroup>& A_particle_group,
    std::shared_ptr<PetscInterface::DMPlexInterface>& neso_mesh,
    std::vector<double>& scalar_dof_kinetic_mesh,
    std::shared_ptr<VantageDataTransfer>& data_transfer, BoutReal N_w) {
  // set a constant density across the entire kinetic mesh
  const size_t ncell = scalar_dof_kinetic_mesh.size();
  for (size_t ic = 0; ic < ncell; ic++) {
    // particle_weights are copied to all particles in this cell.
    // we multiply the initial density by the volume to get particle number,
    // then divide by markers per cell to divide them between the requested markers,
    // then divide by N_w to get the weight of each marker.
    const REAL cell_volume = neso_mesh->dmh->get_cell_volume(static_cast<int>(ic));
    const INT nmarkers_per_cell = A_particle_group->get_npart_cell(static_cast<int>(ic));
    const REAL particle_weights = initial_neutral_density * cell_volume
                                  / static_cast<BoutReal>(nmarkers_per_cell) / N_w;
    scalar_dof_kinetic_mesh.at(ic) = particle_weights;
  }
  // now copy the data to internal variables
  data_transfer->evaluate_scalar_to_particle_property(scalar_dof_kinetic_mesh,
                                                      A_particle_group, "WEIGHT");
}

void update_particle_properties_from_plasma(
    std::shared_ptr<VantageDataTransfer>& data_transfer,
    std::shared_ptr<ParticleGroup>& A_particle_group, Field2D& Ni, Field2D& Ti,
    std::vector<Field2D>& ion_velocity, Field2D& Ne, Field2D& Te) {
  data_transfer->evaluate_scalar_to_particle_property(Ni, A_particle_group,
                                                      "FLUID_DENSITY");
  data_transfer->evaluate_scalar_to_particle_property(Ti, A_particle_group,
                                                      "FLUID_TEMPERATURE");
  data_transfer->evaluate_vector_to_particle_property(ion_velocity, A_particle_group,
                                                      "FLUID_FLOW_SPEED");
  data_transfer->evaluate_scalar_to_particle_property(Ne, A_particle_group,
                                                      "ELECTRON_DENSITY");
  data_transfer->evaluate_scalar_to_particle_property(Te, A_particle_group,
                                                      "ELECTRON_TEMPERATURE");
}

// Calculate rec marker weights so that they correspond to local ion density.
// Reads ion density from FLUID_DENSITY so that must be kept up to date.
void set_recombination_marker_weights(
    std::shared_ptr<ParticleGroup>& marker_group,
    std::shared_ptr<PetscInterface::DMPlexInterface>& neso_mesh,
    std::vector<double>& dof_kinetic_mesh_scalar,
    std::shared_ptr<VantageDataTransfer>& data_transfer, BoutReal N_w) {

  // Weight of one marker per unit density
  const size_t ncell = dof_kinetic_mesh_scalar.size();
  for (size_t ic = 0; ic < ncell; ic++) {
    const REAL cell_volume = neso_mesh->dmh->get_cell_volume(static_cast<int>(ic));
    const INT nmarkers_per_cell = marker_group->get_npart_cell(static_cast<int>(ic));
    dof_kinetic_mesh_scalar.at(ic) =
        cell_volume / static_cast<BoutReal>(nmarkers_per_cell) / N_w;
  }
  // Upload to device as "WEIGHT" property
  data_transfer->evaluate_scalar_to_particle_property(dof_kinetic_mesh_scalar,
                                                      marker_group, "WEIGHT");

  // Multiply by ion density on-device:
  // - Weight of one marker per unit density * ion density = actual marker weight
  particle_loop(
      "Update weight of ions", marker_group,
      [=](auto ion_dens_prop, auto weight_prop) {
        weight_prop.at(0) *= ion_dens_prop.at(0);
      },
      Access::read(Sym<REAL>("FLUID_DENSITY")), Access::write(Sym<REAL>("WEIGHT")))
      ->execute();
}

// Create a ParticleSubGroup from particles that are in a cell with nonzero Ne.
ParticleSubGroupSharedPtr create_particle_sub_group_in_plasma_volume(
    std::shared_ptr<ParticleGroup>& A_particle_group,
    const REAL electron_density_threshold) {
  ParticleSubGroupSharedPtr particle_group_in_plasma = particle_sub_group(
      A_particle_group, [=](auto ne) { return (ne[0] > electron_density_threshold); },
      Access::read(Sym<REAL>("ELECTRON_DENSITY")));
  return particle_group_in_plasma;
}

Vantage::Vantage(std::string name, Options& alloptions, Solver* solver)
    : NamedComponent(name, {}) {

  //Get BOUT++ mesh and comm, throw if mesh not 2D
  bout_mesh = bout::globals::mesh;
  sycl_target = std::make_shared<SYCLTarget>(0, BoutComm::get());

  if (bout_mesh->GlobalNz != 1) {
    throw BoutException(
        "VANTAGE currently only supports 2D grids, but the provided grid has "
        "GlobalNz = {}. Set MZ = 1 on the top of the input file (root level).",
        bout_mesh->GlobalNz);
  }

  // int main(int argc, char** argv) {
  // initialise_mpi(&argc, &argv);
  // attempt to call BOUT to
  // get information from a BOUT
  // mesh object
  // N.B. Comment the next three lines
  // to permit compilation as is

  // BoutInitialise(argc, argv);
  // Mesh* bout_mesh = Mesh::create(&Options::root()["mesh"]);
  // TODO: tidy up the above

  Options& mesh_options = alloptions["dmplex"]; // [mesh]
  Options& options = alloptions[name];          // [vantage]

  Options& units = alloptions["units"];
  BoutReal inv_meters_cubed = get<BoutReal>(units["inv_meters_cubed"]);
  BoutReal eV = get<BoutReal>(units["eV"]);
  BoutReal pascal = SI::qe * eV * inv_meters_cubed;
  BoutReal meters = get<BoutReal>(units["meters"]);
  BoutReal seconds = get<BoutReal>(units["seconds"]);

  N_w = options["N_w"]
            .doc("Normalisation parameter: number of particles (normalised) per "
                 "unit weight. Default = 1.1 as a value close but different to unity"
                 "to make sure an incorrect implementation would show up in tests.")
            .withDefault<BoutReal>(1.1);
  electron_density_threshold =
      options["electron_density_reaction_threshold"]
          .doc("Parameter controlling the minimum (normalised) electron density "
               "at which the reactions between neutrals and charged plasma species are "
               "applied.")
          .withDefault<BoutReal>(1.0e-12);
  diagnose_vantage = options["diagnose_vantage"]
                         .doc("Write vantage diagnostics to file.")
                         .withDefault<bool>(true);

  alloptions["units"]["N_w"] = N_w;
  alloptions["units"]["N_w"].setConditionallyUsed();

  // keep dmplex_h5_filename in vantage.cxx to retain access to make_output_path()
  // which should presumably not need to exist within the hermes-3 library
  const std::string dmplex_name = mesh_options["dmplex_name"]
                                      .doc("DMPlex object name.")
                                      .withDefault("hypnotoad_dmplex_mesh");
  const std::string dmplex_h5_filename =
      mesh_options["dmplex_h5_filename"]
          .doc("Filename to use for saving the DMPlex mesh")
          .withDefault("hypnotoad_dmplex_mesh_output.h5");
  const bool use_external_msh =
      mesh_options["use_external_msh"]
          .doc("Use an externally generated .msh file for the kinetic mesh. "
               "Not default and recommendation is false.")
          .withDefault(false);
  // Create and save DMPlex
  // DM dm; // pointer to DMPlex, initialised below
  // This DM is created in SI units without boundary labels
  // create a DMPlex in serial, either from an externally supplied
  // GMSH file and associated data, or directly from the BOUT++ mesh
  if (use_external_msh) {
    basic_mesh_data = kinetic_mesh_data_from_netcdf(bout_mesh);
  } else {
    basic_mesh_data = kinetic_mesh_data_from_Bout_mesh(bout_mesh, mesh_options);
  }
  // create the DMPlex in serial
  create_dmplex_in_serial(basic_mesh_data, dm);
  // distribute DMPlex across cores
  PetscSF
      sf_kinetic_mesh; // Petsc variable that records map of vertices from original vector to distributed vector indices
  PetscInterface::generic_distribute(&dm, BoutComm::get(), 1, &sf_kinetic_mesh);
  // get NESO-Particles map derived from sf_kinetic_mesh
  // necessary to construct the coupler_map and hence the mesh_coupler_dg0 object
  kinetic_mesh_map =
      PetscInterface::get_global_distributed_points_map(dm, sf_kinetic_mesh);
  // label DMPlex boundaries
  PetscInterface::label_all_dmplex_boundaries(dm, PetscInterface::face_sets_label, 100);
  // diagnose the DMPlex by writing to file
  dmplex_filepath = make_output_path(dmplex_h5_filename, alloptions);
  if (diagnose_vantage) {
    write_dmplex_to_file(dm, dmplex_name, dmplex_filepath);
  }
  // Create paths for other diagnostics
  mpi_rank = sycl_target->comm_pair.rank_parent;
  vantage_dump_filepath =
      make_output_path(fmt::format("BOUT.dmp.vantage.{}.nc", mpi_rank), alloptions);
  particle_data_filepath = make_output_path("particle_trajectories.h5part", alloptions);

  // Normalise DMPlex after creation to go from SI to normalised units
  // Get local coords object (i.e. per rank) and scale it - this scales entire mesh
  // All following interactions with the DMPlex will be in normalised units.
  Vec coords = nullptr;
  PETSCCHK(DMGetCoordinatesLocal(dm, &coords));
  if (coords != nullptr) {
    PETSCCHK(VecScale(coords, 1 / meters));
  }

  /*
   *
   *
   *
   *
   *
   * Below here we setup basic advection on the dmplex
   *
   *
   *
   *
   *
   *
   */
  {

    test_mass_conservation =
        options["test_mass_conservation"]
            .doc("Check that mass is conserved at runtime. Default = true")
            .withDefault(true);

    // Normalisations
    // Charge for ionised species in IZ reaction and mass of ion and neutral
    charge = options["charge"].doc("Particle charge. electrons = -1").withDefault(1.0);
    AA = options["AA"].doc("Particle atomic mass. Proton = 1").withDefault(1.0);
    // check mass positive
    ASSERT1(AA > 0.0);
    // Initial neutral parameters
    const BoutReal initial_neutral_pressure =
        options["initial_neutral_pressure"]
            .doc(
                "Initial neutral pressure for VANTAGE kinetic neutrals [Pa], default = 1")
            .withDefault(1.0)
        / pascal;
    const BoutReal initial_neutral_temperature =
        options["initial_neutral_temperature"]
            .doc("Initial neutral temperature for VANTAGE kinetic neutrals [eV], default "
                 "= 1")
            .withDefault(1.0)
        / eV;
    // check initial neutral pressure is greater than or equal to zero
    ASSERT1(initial_neutral_pressure >= 0.0);
    // checking initial temperature greater than zero before division
    ASSERT1(initial_neutral_temperature > 0.0);
    initial_neutral_density = initial_neutral_pressure / initial_neutral_temperature;
    // standard deviation (thermal speed) from initial condition
    const BoutReal initial_neutral_thermal_speed =
        std::sqrt(initial_neutral_temperature / AA);
    const int npart_per_cell = options["npart_per_cell"]
                                   .doc("Number of VANTAGE kinetic neutral particles per "
                                        "cell during initialisation")
                                   .withDefault(1);

    // Plasma parameters
    // Density and temperature come from the Hermes-3 state in finally().
    const BoutReal background_ion_Vx = options["background_ion_Vx"].withDefault(0.0);
    const BoutReal background_ion_Vy = options["background_ion_Vy"].withDefault(0.0);
    const std::vector<BoutReal> V_background = {background_ion_Vx, background_ion_Vy};

    // Reaction settings
    const REAL iz_rate_override =
        options["iz_rate_override"]
            .doc("Ionisation rate override (weight s^-1, normalised units). "
                 "Negative = use AMJUEL rate.")
            .withDefault(-1.0);
    const REAL rec_rate_override =
        options["rec_rate_override"]
            .doc("Recombination rate override (weight s^-1, normalised units).")
            .withDefault(-1.0);
    const int rec_markers_per_cell = options["rec_markers_per_cell"].withDefault(1000);

    // Other settings
    neutral_species =
        options["neutral_species"].doc("Name of the neutral species to use in VANTAGE");

    coupling_mode = options["coupling_mode"]
                        .doc("neutrals_only: VANTAGE runs without plasma. "
                             "one_way_coupling: VANTAGE reads plasma of ion_species. "
                             "two_way_coupling: VANTAGE also sends sources to plasma.")
                        .withDefault(VantageCouplingMode::neutrals_only);
    output_info.write("\tVANTAGE: coupling mode {:s}\n", toString(coupling_mode));

    if (coupling_mode != VantageCouplingMode::neutrals_only) {
      ion_species = options["ion_species"]
                        .doc("Name of the ion corresponding to the VANTAGE neutral "
                             "species. Needed unless coupling_mode = neutrals_only")
                        .as<std::string>();
      output_info.write("\tVANTAGE: reading plasma of ion species '{:s}'\n", ion_species);
      // Same option and default as evolve_density, so the floors match
      ion_density_floor = alloptions[ion_species]["density_floor"]
                              .doc("Minimum density floor")
                              .withDefault(1e-7);
    }

    linearise_sources =
        options["linearise_sources"]
            .doc("If true, scale Srec linearly with Ni during plasma step")
            .withDefault(false);

    linearisation_correction =
        options["linearisation_correction"]
            .doc("If true, correct the VANTAGE sources to account for "
                 "their difference on the plasma side due to linearisation")
            .withDefault(false);

    if (linearise_sources and coupling_mode != VantageCouplingMode::two_way_coupling) {
      throw BoutException("VANTAGE: linearise_sources = true needs two_way_coupling");
    }

    const REAL boundary_intersection_tolerance =
        options["boundary_intersection_tolerance"]
            .doc("NESO-Particles setting: Tolerance for intersection of trajectories and "
                 "the line segments that form the boundary. If particles are passing "
                 "through corners try increasing this value (default 0.0).")
            .withDefault(0.0);

    const REAL boundary_reset_distance =
        options["boundary_reset_distance"]
            .doc("NESO-Particles setting: Distance at which particles are reset after "
                 "boundary reflection, try increasing if particles at shallow glancing "
                 "angles are escaping the domain (meters, default 1.0e-9m)")
            .withDefault(1.0e-9)
        / meters;

    const int ndim = 2;
    nsteps = options["nsteps"]
                 .doc("Number of VANTAGE steps per coupling timestep")
                 .withDefault(10);
    // Coupling timestep currently constrained to be the same as output timestep.
    // Same default as BOUT++ solver.
    coupling_timestep = alloptions["solver"]["output_step"].withDefault(
        alloptions["timestep"].withDefault(1.0));
    // VANTAGE substep size
    dt = coupling_timestep / nsteps;
    if (coupling_mode == VantageCouplingMode::two_way_coupling) {
      setPermissions(readWrite("species:{ion}:density_source"));
      if (linearise_sources) {
        setPermissions(readOnly("species:{ion}:density", Regions::Interior));

        // Hermes-3 sources integrated over plasma iterations
        // to ensure it's synchronised between codes
        solver->add(intS_hermes, "intS_hermes");
      }
      substitutePermissions("ion", {ion_species});
    }
    const int rng_samples = options["rng_samples"]
                                .doc("Number of RNG samples to prepare per-particle")
                                .withDefault(40);

    // Create a mesh interface from the DM
    neso_mesh = std::make_shared<PetscInterface::DMPlexInterface>(dm, 0, BoutComm::get());
    // Create a mapper for mapping particles into cells.
    auto mapper =
        std::make_shared<PetscInterface::DMPlexLocalMapper>(sycl_target, neso_mesh);
    // Create a domain from the neso_mesh and the mapper.
    auto domain = std::make_shared<Domain>(neso_mesh, mapper);
    // get the cell volumes from neso_mesh on the plasma mesh, in the compound index
    neso_mesh_cell_volumes_on_plasma_mesh = get_cell_volumes_on_plasma_mesh(
        dm, kinetic_mesh_map, basic_mesh_data, neso_mesh, bout_mesh);
    // if requested, check that neso_mesh cell volumes are identical
    // to bout_mesh cell volumes, otherwise, exit.
    if (mesh_options["test_dmplex_cell_volumes"].withDefault(true)) {
      check_cell_volumes(neso_mesh_cell_volumes_on_plasma_mesh, bout_mesh, alloptions);
    }
    if (mesh_options["test_dmplex_cell_centres"].withDefault(true)) {
      check_cell_centres(
          alloptions, dm, kinetic_mesh_map, basic_mesh_data, neso_mesh, bout_mesh,
          mesh_options["dmplex_cell_centre_absolute_tolerance"].withDefault(1.0e-12),
          mesh_options["dmplex_cell_centre_relative_tolerance"].withDefault(0.0));
    }

    // create a Reactions particle spec
    auto particle_spec_builder = ParticleSpecBuilder(ndim);
    auto electron_species = Species("ELECTRON");
    auto main_species = Species("ION", AA, charge, 0);
    std::vector<Species> fluid_species = {electron_species, main_species};
    particle_spec_builder.add_particle_prop(Properties<REAL>(
        fluid_species,
        std::vector<int>{default_properties.temperature, default_properties.density,
                         default_properties.source_energy,
                         default_properties.source_density}));
    particle_spec_builder.add_particle_prop(
        Properties<REAL>(fluid_species,
                         std::vector<int>{default_properties.source_momentum}),
        ndim);
    ParticleSpec additional_props{
        ParticleProp(Sym<REAL>("TSP"), 2),
        ParticleProp(Sym<REAL>("FLUID_DENSITY"), 1),
        ParticleProp(Sym<REAL>("FLUID_FLOW_SPEED"), ndim),
        ParticleProp(Sym<REAL>("FLUID_TEMPERATURE"), 1),
        ParticleProp(Sym<REAL>("WEIGHT_V2"), 1),
        ParticleProp(Sym<REAL>("WEIGHT_V"), ndim),
    };

    particle_spec_builder.add_particle_spec(additional_props);
    ParticleSpec particle_spec = particle_spec_builder.get_particle_spec();

    // Create a Particle group with our specied particle properties.
    A_particle_group =
        std::make_shared<ParticleGroup>(domain, particle_spec, sycl_target);

    // Create some particle data

    std::mt19937 rng_pos(static_cast<std::mt19937::result_type>(52234234 + mpi_rank));
    std::mt19937 rng_vel(static_cast<std::mt19937::result_type>(52234231 + mpi_rank));
    std::vector<std::vector<double>> positions;
    std::vector<int> particle_cell_ids;

    uniform_within_dmplex_cells(neso_mesh, npart_per_cell, positions, particle_cell_ids,
                                &rng_pos);

    const int N_actual = static_cast<int>(particle_cell_ids.size());
    // use the 3D definition of sigma here, but note ndim = 2 for now
    auto velocities = NESO::Particles::normal_distribution(
        N_actual, 2, 0.0, initial_neutral_thermal_speed, rng_vel);

    int id_offset = 0;
    MPICHK(MPI_Exscan(&N_actual, &id_offset, 1, MPI_INT, MPI_SUM,
                      sycl_target->comm_pair.comm_parent));

    // This is host space to create particle data in before pushing the
    // particles into the ParticleGroup
    ParticleSet initial_distribution(N_actual, particle_spec);
    for (int px = 0; px < N_actual; px++) {
      const auto pxu = static_cast<std::size_t>(px);

      for (int dimx = 0; dimx < ndim; dimx++) {
        const auto dimu = static_cast<std::size_t>(dimx);

        initial_distribution[Sym<REAL>("POSITION")][px][dimx] = positions[dimu][pxu];
        initial_distribution[Sym<REAL>("VELOCITY")][px][dimx] = velocities[dimu][pxu];
      }
      // Plasma properties are set from the state before the first reaction step
      initial_distribution[Sym<REAL>("ION_DENSITY")][px][0] = 0.0;
      initial_distribution[Sym<REAL>("ION_SOURCE_DENSITY")][px][0] = 0.0;
      initial_distribution[Sym<REAL>("ION_SOURCE_ENERGY")][px][0] = 0.0;
      initial_distribution[Sym<REAL>("ELECTRON_DENSITY")][px][0] = 0.0;
      initial_distribution[Sym<REAL>("ELECTRON_TEMPERATURE")][px][0] = 0.0;
      initial_distribution[Sym<REAL>("ELECTRON_SOURCE_DENSITY")][px][0] = 0.0;
      initial_distribution[Sym<REAL>("ELECTRON_SOURCE_ENERGY")][px][0] = 0.0;
      for (int dimx = 0; dimx < ndim; dimx++) {
        initial_distribution[Sym<REAL>("ION_SOURCE_MOMENTUM")][px][dimx] = 0.0;
        initial_distribution[Sym<REAL>("ELECTRON_SOURCE_MOMENTUM")][px][dimx] = 0.0;
      }
      initial_distribution[Sym<INT>("CELL_ID")][px][0] = particle_cell_ids.at(pxu);
      initial_distribution[Sym<INT>("ID")][px][0] = px + id_offset;
      initial_distribution[Sym<REAL>("WEIGHT")][px][0] = 1.0;
      // these diagnostic properties are updated by write_kinetic_velocity_moment_diagnostics()
      initial_distribution[Sym<REAL>("WEIGHT_V2")][px][0] = 0.0;
      for (int dimx = 0; dimx < ndim; dimx++) {
        initial_distribution[Sym<REAL>("WEIGHT_V")][px][dimx] = 0.0;
      }
    }
    // Add the new particles to the particle group
    A_particle_group->add_particles_local(initial_distribution);
    // Get the number of cells in the kinetic (neutral) mesh owned on this process
    const int num_cells_owned_kinetic_mesh = neso_mesh->get_cell_count();
    // allocate buffer vector for scalar projection/evaluation of NESO-Particles
    // properties on to the kinetic mesh
    scalar_dof_kinetic_mesh =
        std::vector<REAL>(static_cast<size_t>(num_cells_owned_kinetic_mesh));
    // object for transferring data between kinetic and bout mesh degree-of-freedom vectors
    mesh_coupler_dg0 = get_mesh_coupler(dm, kinetic_mesh_map, basic_mesh_data, bout_mesh);
    // object for evaluating/projecting particle properties
    // between the kinetic mesh degree-of-freedom vector and particles
    project_eval_dg0 = std::make_shared<PetscInterface::DMPlexProjectEvaluateDG>(
        neso_mesh, sycl_target, "DG", 0);

    // Object for transferring data between BOUT++ and NESO-Particles data formats
    this->data_transfer = std::make_shared<VantageDataTransfer>(
        neso_mesh, project_eval_dg0, mesh_coupler_dg0, bout_mesh, ndim);

    // vectors for storing an ion density on the kinetic mesh
    virtual_ion_density_kmsh =
        std::vector<REAL>(static_cast<size_t>(num_cells_owned_kinetic_mesh), 0.0);
    total_density =
        std::vector<REAL>(static_cast<size_t>(num_cells_owned_kinetic_mesh), 0.0);
    // Field2D for storing plasma data coming from the plasma mesh
    Ni = Field2D{0.0, bout_mesh};
    Ne = Field2D{0.0, bout_mesh};
    Ti = Field2D{0.0, bout_mesh};
    Te = Field2D{0.0, bout_mesh};
    ion_velocity = std::vector<Field2D>{Field2D{background_ion_Vx, bout_mesh},
                                        Field2D{background_ion_Vy, bout_mesh}};
    // Emulated ion density for runtime mass conservation check between Siz and Srec
    virtual_ion_density = Field2D{0.0, bout_mesh};
    // Total density source averaged over VANTAGE call
    S_vantage = Field2D{0.0, bout_mesh};

    // Linearised density source and VANTAGE-side Ni
    dS_dNi = Field2D{0.0, bout_mesh};
    Ni_vantage = Field2D{0.0, bout_mesh};
    intS_hermes_previous = Field3D{0.0, bout_mesh};
    intS_vantage_change = Field2D{0.0, bout_mesh};
    intS_difference = Field2D{0.0, bout_mesh};

    // RNG kernel
    // Used for sampling from velocity distribution for REC/CX
    // ------------------------------------------------------------------------------

    auto rng_kernel =
        get_uniform_rng_kernel(sycl_target, static_cast<size_t>(rng_samples));

    // Recombination reaction
    // ------------------------------------------------------------------------------
    // Create Maxwellian distribution of recombination markers according to fluid
    // properties Add them to a new particle group representing the markers
    //

    // Options and constants

    // Make new particle group just for the markers
    marker_group = std::make_shared<ParticleGroup>(domain, particle_spec, sycl_target);

    // Give particle group initial kinetic values (positions and velocities)
    // Numerical settings: weight, stdev, species ID
    ParticleSet maxwellian_markers = uniform_cellwise_maxwellian<ndim>(
        sycl_target, neso_mesh, particle_spec, rec_markers_per_cell, 1.0, 1.0, -1);

    marker_group->add_particles_local(maxwellian_markers);

    // Wrappers & controllers
    // ------------------------------------------------------------------------------

    this->source_manager = std::make_shared<VantageSourceManager>(
        neso_mesh, data_transfer, bout_mesh, units);
    // extract the units for the sources below
    const BoutReal Nnorm = get<BoutReal>(units["inv_meters_cubed"]);
    const BoutReal Omega_ci = 1 / get<BoutReal>(units["seconds"]);

    const REAL remove_threshold = options["remove_threshold"].withDefault(1.0e-10);
    const REAL merge_threshold = options["merge_threshold"].withDefault(1.0e-2);

    auto remove_wrapper = std::make_shared<TransformationWrapper>(
        std::vector<std::shared_ptr<MarkingStrategy>>{make_direct_marking_strategy(
            "removal_marker", [=](auto w) { return w[0] < remove_threshold; },
            Access::read(Sym<REAL>("WEIGHT")))},
        make_transformation_strategy<SimpleRemovalTransformationStrategy>());

    // TODO: Replace with newer, momentum conservative merging strategy
    auto merge_wrapper = std::make_shared<TransformationWrapper>(
        std::vector<std::shared_ptr<MarkingStrategy>>{make_direct_marking_strategy(
            "merge_marker", [=](auto w) { return w[0] < merge_threshold; },
            Access::read(Sym<REAL>("WEIGHT")))},
        make_transformation_strategy<MergeTransformationStrategy<ndim>>());

    // Ionisation reaction transforms and controller
    auto accumulator_transform_iz = std::make_shared<CellwiseAccumulator<REAL>>(
        A_particle_group, std::vector<std::string>{"ION_SOURCE_DENSITY"});

    auto iz_accumulator_real_transform_wrapper = std::make_shared<TransformationWrapper>(
        std::dynamic_pointer_cast<TransformationStrategy>(accumulator_transform_iz));

    auto ion_source_density_zeroer =
        make_transformation_strategy<ParticleDatZeroer<REAL>>(
            std::vector<std::string>{"ION_SOURCE_DENSITY"});

    std::vector<std::shared_ptr<TransformationWrapper>> child_transforms =
        std::vector{remove_wrapper, merge_wrapper};
    std::vector<std::shared_ptr<TransformationWrapper>> parent_transforms_iz =
        std::vector{iz_accumulator_real_transform_wrapper, remove_wrapper, merge_wrapper};

    this->reaction_controller =
        std::make_unique<ReactionController>(parent_transforms_iz, child_transforms);

    this->source_manager->add_source(
        "Siz", "ION_SOURCE_DENSITY", "m^-3 s^-1", Nnorm * Omega_ci, "Density source",
        "Ionisation density source", accumulator_transform_iz, A_particle_group,
        ion_source_density_zeroer);

    // Recombination transforms and controller

    auto accumulator_transform_rec = std::make_shared<CellwiseAccumulator<REAL>>(
        marker_group, std::vector<std::string>{"ION_SOURCE_DENSITY"});

    auto recomb_accumulator_transform_wrapper = std::make_shared<TransformationWrapper>(
        std::dynamic_pointer_cast<TransformationStrategy>(accumulator_transform_rec));

    std::vector<std::shared_ptr<TransformationWrapper>> parent_transforms_rec =
        std::vector{recomb_accumulator_transform_wrapper, remove_wrapper, merge_wrapper};

    this->recombination_controller =
        std::make_unique<ReactionController>(parent_transforms_rec, child_transforms);

    this->source_manager->add_source(
        "Srec", "ION_SOURCE_DENSITY", "m^-3 s^-1", Nnorm * Omega_ci, "Density source",
        "Recombination density source", accumulator_transform_rec, marker_group,
        ion_source_density_zeroer);

    // Ionisation reaction
    // ------------------------------------------------------------------------------
    main_species.set_id(0);

    // Reaction rates
    // ---------------------------

    if (iz_rate_override >= 0.0) {
      // User-set iz_rate_override (note that FixedRateData is in weight/s)
      // energy_rate = iz_rate_override
      auto iz_rate_data = FixedRateData(iz_rate_override);
      auto ionisation_reaction = ElectronImpactIonisation<FixedRateData, FixedRateData>(
          A_particle_group->sycl_target, iz_rate_data, iz_rate_data, main_species,
          electron_species);

      this->reaction_controller->add_reaction(
          std::make_shared<decltype(ionisation_reaction)>(ionisation_reaction));

    } else {
      // AMJUEL derived rate and energy rate
      const hermes::AmjuelData iz_rate_amjuel("H.4_2.1.5", alloptions);
      const hermes::AmjuelData iz_energy_rate_amjuel("H.10_2.1.5", alloptions);
      auto iz_rate_coeffs = convert_amjuel_format(iz_rate_amjuel.get_coeffs());
      auto iz_energy_rate_coeffs =
          convert_amjuel_format(iz_energy_rate_amjuel.get_coeffs());

      // Remap names: ionisation reaction expects "FLUID_TEMPERATURE" etc.
      auto ionisation_rate_map = get_default_map();
      ionisation_rate_map[default_properties.fluid_density] = "ELECTRON_DENSITY";
      ionisation_rate_map[default_properties.fluid_temperature] = "ELECTRON_TEMPERATURE";

      auto iz_rate_data = AMJUEL2DData<9, 9>(1.0, inv_meters_cubed, eV, seconds,
                                             iz_rate_coeffs, ionisation_rate_map);

      auto iz_energy_rate_data = AMJUEL2DData<9, 9>(
          1.0, inv_meters_cubed, eV, seconds, iz_energy_rate_coeffs, ionisation_rate_map);

      auto ionisation_reaction =
          ElectronImpactIonisation<AMJUEL2DData<9, 9>, AMJUEL2DData<9, 9>>(
              A_particle_group->sycl_target, iz_rate_data, iz_energy_rate_data,
              main_species, electron_species, ionisation_rate_map);

      this->reaction_controller->add_reaction(
          std::make_shared<decltype(ionisation_reaction)>(ionisation_reaction));
    }

    // Recombination reaction
    // ------------------------------------------------------------------------------

    auto rec_marker_species = Species("ION", 1.0, 0.0, -1);

    // This sampler will calculate marker momentum from fluid plasma conditions
    // TODO: Do I need a separate rng kernel?
    auto constant_rate_cross_section = ConstantRateCrossSection(1.0);
    BoutReal normalised_potential_energy = 13.6 / eV;
    auto rec_reaction_kernel = RecombReactionKernels<2>(
        rec_marker_species, electron_species, normalised_potential_energy);

    auto rec_data_calc_sampler =
        FilteredMaxwellianSampler<2, decltype(constant_rate_cross_section)>(
            1 / rec_marker_species.get_mass(), constant_rate_cross_section, rng_kernel);

    // Set neutrals to be products of recombination
    const int out_state = static_cast<int>(main_species.get_id());
    std::array<int, 1> rec_out_states = {out_state};

    if (rec_rate_override >= 0.0) {

      auto rec_data = FixedRateData(rec_rate_override);
      auto rec_energy_data = FixedRateData(rec_rate_override);

      // Container for objects allowing calculation of parameters within
      // the recombination kernel: sampled velocity and the radiation
      // energy loss source. Must be in this order.
      auto rec_data_calc_obj =
          DataCalculator<decltype(rec_energy_data), decltype(rec_data_calc_sampler)>(
              rec_energy_data, rec_data_calc_sampler);

      // Create reaction object
      auto rec_reaction =
          LinearReactionBase<1, decltype(rec_data), decltype(rec_reaction_kernel),
                             decltype(rec_data_calc_obj)>(
              sycl_target, static_cast<int>(rec_marker_species.get_id()), rec_out_states,
              rec_data, rec_reaction_kernel, rec_data_calc_obj);

      this->recombination_controller->add_reaction(
          std::make_shared<decltype(rec_reaction)>(rec_reaction));

    } else {

      // AMJUEL derived rate and energy rate
      const hermes::AmjuelData rec_rate_amjuel("H.4_2.1.8", alloptions);
      const hermes::AmjuelData rec_energy_rate_amjuel("H.10_2.1.8", alloptions);
      auto rec_rate_coeffs = convert_amjuel_format(rec_rate_amjuel.get_coeffs());
      auto rec_energy_rate_coeffs =
          convert_amjuel_format(rec_energy_rate_amjuel.get_coeffs());

      auto rec_rate_map = get_default_map();
      rec_rate_map[default_properties.fluid_density] = "ELECTRON_DENSITY";
      rec_rate_map[default_properties.fluid_temperature] = "ELECTRON_TEMPERATURE";

      auto rec_data = AMJUEL2DData<9, 9>(1.0, inv_meters_cubed, eV, seconds,
                                         rec_rate_coeffs, rec_rate_map);

      auto rec_energy_data = AMJUEL2DData<9, 9>(1.0, inv_meters_cubed, eV, seconds,
                                                rec_energy_rate_coeffs, rec_rate_map);

      // Container for objects allowing calculation of parameters within
      // the recombination kernel: sampled velocity and the radiation
      // energy loss source. Must be in this order.
      auto rec_data_calc_obj =
          DataCalculator<decltype(rec_energy_data), decltype(rec_data_calc_sampler)>(
              rec_energy_data, rec_data_calc_sampler);

      // Create reaction object
      auto rec_reaction =
          LinearReactionBase<1, decltype(rec_data), decltype(rec_reaction_kernel),
                             decltype(rec_data_calc_obj)>(
              sycl_target, static_cast<int>(rec_marker_species.get_id()), rec_out_states,
              rec_data, rec_reaction_kernel, rec_data_calc_obj);

      this->recombination_controller->add_reaction(
          std::make_shared<decltype(rec_reaction)>(rec_reaction));
    }

    // Boundary handling
    // ------------------------------------------------------------------------------

    // Create the boundary interaction objects
    std::map<PetscInt, std::vector<PetscInt>> boundary_groups;
    // boundary_groups[1] = {100, 200};
    boundary_groups[1] = {100};

    b2d = std::make_shared<PetscInterface::BoundaryInteraction2D>(
        sycl_target, neso_mesh, boundary_groups, boundary_intersection_tolerance);
    reflection = std::make_shared<BoundaryReflection>(ndim, boundary_reset_distance);
  };

  // Initialisation
  // ------------------------------------------------------------------------------
  // set weights from a constant initial density
  set_initial_particle_weights(initial_neutral_density, A_particle_group, neso_mesh,
                               scalar_dof_kinetic_mesh, data_transfer, N_w);
  diagnostics_manager = std::make_unique<VantageDiagnosticsManager>(
      make_output_path("BOUT.dmp.vantage.particle.moments", alloptions), neso_mesh,
      neso_mesh_cell_volumes_on_plasma_mesh, A_particle_group, data_transfer,
      this->source_manager, N_w, AA, bout_mesh, units, vantage_dump_filepath,
      diagnose_vantage);

  this->source_manager->update_all_sources(dt);
  // Object for particle_trajectories.h5part file.
  // Close it straight away to ensure that it's closed in event of a crash.
  // h5part->write re-opens it when needed.
  if (diagnose_vantage) {
    h5part = std::make_shared<H5Part>(particle_data_filepath, A_particle_group,
                                      Sym<REAL>("POSITION"), Sym<REAL>("VELOCITY"));
    h5part->close();
  }

  // Register VANTAGE timestep scheduler.
  // https://bout-dev.readthedocs.io/en/latest/user_docs/time_integration.html#monitoring-the-simulation-output
  // By default, it runs before the dump is written. (FRONT mode)
  // If statement prevents segfault in the unit test where there is no solver.
  if (solver != nullptr) {
    solver->addMonitor(&this->monitor, Solver::FRONT);
  }
}

void Vantage::apply_boundary_conditions(ParticleSubGroupSharedPtr aa) {
  auto sub_groups = b2d->post_integration(aa);
  for (auto& gx : sub_groups) {
    reflection->execute(gx.second, Sym<REAL>("POSITION"), Sym<REAL>("VELOCITY"),
                        Sym<REAL>("TSP"), b2d->previous_position_sym);
  }
}

// Initialisation/construction that needs the plasma from the state.
// Executed during the first monitor call (iteration 0)
void Vantage::initialise_from_plasma(BoutReal time) {
  // update particle properties from the plasma
  update_particle_properties_from_plasma(data_transfer, A_particle_group, Ni, Ti,
                                         ion_velocity, Ne, Te);

  // VANTAGE's ion inventory starts from the plasma ion density
  virtual_ion_density = Ni;
  data_transfer->transfer_scalar_to_kinetic_mesh(virtual_ion_density,
                                                 virtual_ion_density_kmsh);

  // write velocity moment diagnostics
  diagnostics_manager->update_kinetic_velocity_moments();
  diagnostics_manager->write_kinetic_velocity_moment_diagnostics(
      0, virtual_ion_density_kmsh);
  diagnostics_manager->transfer_moments_to_plasma_mesh();

  // mass for conservation check
  neutral_density = diagnostics_manager->get_density_kinetic_mesh();
  // for (size_t ic=0; ic< static_cast<size_t>(neso_mesh->get_cell_count());ic++){
  //   total_density.at(ic) = neutral_density.at(ic) + ion_density_kmsh.at(ic);
  // }
  total_mass_initial = calculate_total_mass(neutral_density, neso_mesh);
  total_mass_initial += calculate_total_mass(virtual_ion_density,
                                             this->neso_mesh_cell_volumes_on_plasma_mesh);

  // Initialise particle time at the simulation time, so the VANTAGE dump
  // times match the Hermes-3 output times
  particle_time = time;
  diagnostics_manager->write_bout_diagnostics(virtual_ion_density, particle_time);
}

int VantageMonitor::call(Solver* UNUSED(solver), BoutReal time, int iter, int nout) {

  // At the 0th timestep (before the first timestep), finish the initialisation
  if (iter == 0) {
    vantage->initialise_from_plasma(time);
  }
  // Compute the sources for the next coupling step, if there is one
  if (iter < nout) {
    return vantage->advance_vantage(time);
  }
  return 0;
}

// Function called by the Monitor to advance kinetic neutrals for some number of VANTAGE timesteps
int Vantage::advance_vantage(BoutReal time) {
  // Catch any bugs that would make steps go out of sync
  if (std::abs(time - particle_time) > 1e-6 * coupling_timestep) {
    throw BoutException("VANTAGE: called at t = {}, but the neutrals are at t = {}. "
                        "VANTAGE calls must be coupling_timestep = {} apart.",
                        time, particle_time, coupling_timestep);
  }

  // Send plasma data to recombination markers
  update_particle_properties_from_plasma(data_transfer, marker_group, Ni, Ti,
                                         ion_velocity, Ne, Te);
  // Calculate rec marker weight which becomes kinetic representation of ion density.
  // Reads the FLUID_DENSITY just sent to the markers.
  set_recombination_marker_weights(marker_group, neso_mesh, scalar_dof_kinetic_mesh,
                                   data_transfer, N_w);

  // Advection & rest of code
  // ------------------------------------------------------------------------------

  auto lambda_apply_timestep_reset = [&](auto aa) {
    particle_loop(
        aa,
        [=](auto TSP) {
          TSP.at(0) = 0.0;
          TSP.at(1) = 0.0;
        },
        Access::write(Sym<REAL>("TSP")))
        ->execute();
  };

  const BoutReal dt_local = this->dt;

  auto lambda_apply_advection_step =
      [=](ParticleSubGroupSharedPtr iteration_set) -> void {
    particle_loop(
        "euler_advection", iteration_set,
        [dt_local](auto VELOCITY, auto POSITION, auto TSP) {
          const REAL dt_left = dt_local - TSP.at(0);
          if (dt_left > 0.0) {
            POSITION.at(0) += dt_left * VELOCITY.at(0);
            POSITION.at(1) += dt_left * VELOCITY.at(1);
            TSP.at(0) = dt_local;
            TSP.at(1) = dt_left;
          }
        },
        Access::read(Sym<REAL>("VELOCITY")), Access::write(Sym<REAL>("POSITION")),
        Access::write(Sym<REAL>("TSP")))
        ->execute();
  };
  auto lambda_pre_advection = [&](auto aa) { b2d->pre_integration(aa); };
  auto lambda_find_partial_moves = [&](auto aa) {
    return static_particle_sub_group(
        aa, [dt_local](auto TSP) { return TSP.at(0) < dt_local; },
        Access::read(Sym<REAL>("TSP")));
  };
  auto lambda_partial_moves_remaining = [&](auto aa) -> bool {
    const int size = static_cast<int>(get_npart_global(aa));
    ;
    return size > 0;
  };
  auto lambda_apply_timestep = [&](auto aa) {
    lambda_apply_timestep_reset(aa);
    lambda_pre_advection(aa);
    lambda_apply_advection_step(aa);
    this->apply_boundary_conditions(aa);
    aa = lambda_find_partial_moves(aa);
    while (lambda_partial_moves_remaining(aa)) {
      lambda_pre_advection(aa);
      lambda_apply_advection_step(aa);
      this->apply_boundary_conditions(aa);
      aa = lambda_find_partial_moves(aa);
    }
  };
  // Create a ParticleSubGroup from particles that are in a cell with nonzero Ne.
  // This makes sure reactions are only applied where the neutrals are within the plasma volume
  const REAL electron_density_threshold = this->electron_density_threshold;
  ParticleSubGroupSharedPtr marker_group_in_plasma =
      create_particle_sub_group_in_plasma_volume(marker_group,
                                                 electron_density_threshold);
  ParticleSubGroupSharedPtr A_particle_group_in_plasma =
      create_particle_sub_group_in_plasma_volume(A_particle_group,
                                                 electron_density_threshold);

  // begin timestepping
  output << "\nBegin VANTAGE iterations \n";

  if (linearise_sources) {
    intS_hermes_change = DC(intS_hermes) - DC(intS_hermes_previous);
    intS_hermes_previous = copy(intS_hermes);
    intS_difference = intS_hermes_change - intS_vantage_change;
  }

  S_vantage = 0.0;
  dS_dNi = 0.0;
  Ni_vantage = Ni;

  for (int stepx = 0; stepx < nsteps; stepx++) {

    output << "Particle time: " << std::to_string(particle_time) << std::endl;
    particle_time += dt;
    A_particle_group->hybrid_move();
    A_particle_group->cell_move();
    lambda_apply_timestep(static_particle_sub_group(A_particle_group));
    // update plasma properties on particles based on their new locations
    update_particle_properties_from_plasma(data_transfer, A_particle_group, Ni, Ti,
                                           ion_velocity, Ne, Te);
    update_particle_properties_from_plasma(data_transfer, marker_group, Ni, Ti,
                                           ion_velocity, Ne, Te);
    // apply reactions to particles with a non-zero electron density property (those neutrals in the plasma)
    reaction_controller->apply(A_particle_group_in_plasma, dt,
                               ControllerMode::standard_mode);
    recombination_controller->apply(marker_group_in_plasma, dt, A_particle_group);

    this->source_manager->update_all_sources(dt);
    Field2D Siz = this->source_manager->get_plasma_mesh_data("Siz");
    Field2D Srec = this->source_manager->get_plasma_mesh_data("Srec");
    const std::vector<REAL> Siz_kmsh = this->source_manager->get_kinetic_mesh_data("Siz");
    const std::vector<REAL> Srec_kmsh =
        this->source_manager->get_kinetic_mesh_data("Srec");

    // "Solve" density
    // Sources are in normalised m^-3 s^-1, so need to multiply by dt
    virtual_ion_density += (Siz + Srec) * dt;
    // Mean ion density source over the advance
    S_vantage += (Siz + Srec) / nsteps;
    data_transfer->transfer_scalar_to_kinetic_mesh(virtual_ion_density,
                                                   virtual_ion_density_kmsh);

    // Linearisation
    dS_dNi += 2.0 * Srec / (floor(Ni_vantage, ion_density_floor) * nsteps);
    // for (size_t ic=0; ic < static_cast<size_t>(neso_mesh->get_cell_count());ic++){
    //   ion_density_kmsh.at(ic) += (Siz_kmsh.at(ic) + Srec_kmsh.at(ic)) * dt;
    // }

    diagnostics_manager->update_kinetic_velocity_moments();
    diagnostics_manager->write_kinetic_velocity_moment_diagnostics(
        stepx + 1, virtual_ion_density_kmsh);
    diagnostics_manager->transfer_moments_to_plasma_mesh();
    // Write to VANTAGE dump files
    // data_transfer->transfer_scalar_to_plasma_mesh(virtual_ion_density_kmsh, ion_density);
    diagnostics_manager->write_bout_diagnostics(virtual_ion_density, particle_time);
    // Write to particle_trajectories file
    if (diagnose_vantage) {
      h5part->write();
    }
  }

  // Correct S_vantage to account for difference in S on the plasma side
  // due to linearisation
  if (linearise_sources && linearisation_correction) {
    S_vantage -= intS_difference / (dt * nsteps);
  }

  // Total density change over the VANTAGE call
  intS_vantage_change = S_vantage * dt * nsteps;

  // Warning: if h5part gets destroyed while open due to crash, you will get a NESO_ASSERT
  // warning which will mask the actual backtrace. In this event
  // you could move this into the loop, but it will have an IO cost.
  if (diagnose_vantage) {
    h5part->close();
  }
  // mass for conservation check
  neutral_density = diagnostics_manager->get_density_kinetic_mesh();
  REAL total_mass_final = calculate_total_mass(neutral_density, neso_mesh);
  total_mass_final += calculate_total_mass(virtual_ion_density,
                                           this->neso_mesh_cell_volumes_on_plasma_mesh);
  if (test_mass_conservation) {
    check_mass_conservation(total_mass_final, total_mass_initial);
  }
  return 0;
}

void Vantage::transform_impl(GuardedOptions& state) {
  if (coupling_mode == VantageCouplingMode::two_way_coupling) {

    // Correct the density source to account for
    Field3D S_linearised = Field3D(S_vantage);

    if (linearise_sources) {
      const Field3D Ni_hermes =
          GET_NOBOUNDARY(Field3D, state["species"][ion_species]["density"]);
      S_linearised += Field3D(dS_dNi) * (Ni_hermes - Field3D(Ni_vantage));

      // Keep track of the Hermes-3 source
      ddt(intS_hermes) = S_linearised;
    }

    add(state["species"][ion_species]["density_source"], S_linearised);
  }
}

void Vantage::finally(const Options& state) {

  // Do not read from state if VANTAGE running standalone
  if (coupling_mode == VantageCouplingMode::neutrals_only) {
    return;
  }

  // Get plasma fields from the state
  const Options& electrons = state["species"]["e"];
  const Options& ions = state["species"][ion_species];

  // DC() averages over Z; the constructor already requires nz = 1.
  Ne = DC(GET_VALUE(Field3D, electrons["density"]));
  Te = DC(GET_VALUE(Field3D, electrons["temperature"]));
  Ni = DC(GET_VALUE(Field3D, ions["density"]));
  Ti = DC(GET_VALUE(Field3D, ions["temperature"]));
}

void Vantage::outputVars(Options& UNUSED(state)) {}

// Destructor to handle VANTAGE related cleanup
Vantage::~Vantage() {
  b2d->free();              // NESO-Particles boundary interaction object
  neso_mesh->free();        // DMPlex interface
  PETSCCHK(DMDestroy(&dm)); // DMPlex mesh
  sycl_target->free();      // VANTAGE compute target
  mesh_coupler_dg0->free();
}

#endif
