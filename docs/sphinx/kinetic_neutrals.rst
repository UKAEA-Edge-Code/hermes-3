.. _sec-kinetic_neutrals:

VANTAGE coupling scheme
==============================



Definitions of time and timesteps
---------------------------------

The coupled Hermes-3 and VANTAGE system evolves in physical time :math:`t` over coupling steps of size :math:`\Delta t`, with the
coupling step index :math:`k`:

.. math::
   :label: vantage-coupling-step

   t_{k+1} = t_{k} + \Delta t.

Each coupling step consists of one VANTAGE call followed by one Hermes-3 call.
The coupling timestep :math:`\Delta t` currently equals the output timestep set
in the input file with ``timestep``.

VANTAGE splits each coupling step into equal substeps of size :math:`\delta t`,
with the VANTAGE substep index :math:`j`:

.. math::
   :label: vantage-substep

   t_{j+1} = t_{j} + \delta t.

The substeps start at the current coupling time and end at the next one, so
:math:`t_{j_k} = t_k` and :math:`t_{j_{k+1}} = t_{k+1}`. The setting
``vantage:nsteps`` sets the number of substeps in each coupling step.

The Hermes-3 solver takes adaptive timesteps :math:`\delta t_m`, with the
Hermes-3 solver step index :math:`m`:

.. math::
   :label: vantage-hermes-step

   t_{m+1} = t_{m} + \delta t_m.

The solver steps also start and end at the coupling times, so
:math:`t_{m_k} = t_k` and :math:`t_{m_{k+1}} = t_{k+1}`. This currently requires
``solver:interpolate_outputs = false``. Otherwise the solver steps past each
coupling time and interpolates the output back to it.

The coupling scheme
-------------------

Hermes-3 and VANTAGE currently use a fully explicit coupling scheme. Consider a
simple case in which Hermes-3 evolves only the ion continuity equation with
two terms: advection and the VANTAGE reaction source :math:`S_V`. There is no
flux through any boundary and no other sources.

.. math::
   :label: vantage-continuity

   \frac{dn_i}{d t} = - \nabla \cdot \Gamma_i + S_V

Hermes-3 first initialises the plasma at :math:`t_{k=0}`, and VANTAGE then creates
the initial neutral particle population. Each coupling step :math:`k` then makes
two calls:

1. VANTAGE moves the neutrals from :math:`t_k` to :math:`t_{k+1}` through the
   plasma frozen at :math:`t_k`. It averages the reaction sources over the
   step, giving :math:`S_V^k`.
2. Hermes-3 advances the plasma from :math:`t_k` to :math:`t_{k+1}`, holding
   :math:`S_V^k` constant.

The table shows the first two coupling steps.

.. list-table::
   :header-rows: 1

   * - Coupling step :math:`k`
     - Call
     - Plasma
     - Neutrals
     - VANTAGE source
   * - :math:`-`
     - Initialisation
     - :math:`t_{k=0}`
     - :math:`t_{k=0}`
     - N/A
   * - :math:`0`
     - VANTAGE
     - :math:`t_{k=0}`
     - :math:`t_{k=0} \to t_{k=1}`
     - :math:`S_V^{k=0}`
   * - :math:`0`
     - Hermes-3
     - :math:`t_{k=0} \to t_{k=1}`
     - :math:`t_{k=1}`
     - :math:`S_V^{k=0}`
   * - :math:`1`
     - VANTAGE
     - :math:`t_{k=1}`
     - :math:`t_{k=1} \to t_{k=2}`
     - :math:`S_V^{k=1}`
   * - :math:`1`
     - Hermes-3
     - :math:`t_{k=1} \to t_{k=2}`
     - :math:`t_{k=2}`
     - :math:`S_V^{k=1}`

Time discretisation in Hermes-3
-------------------------------

Hermes-3 evolves the plasma over adaptive timesteps :math:`\delta t_m` from
:math:`n_i^{m_k}` to :math:`n_i^{m_{k+1}}` until the coupling timestep
:math:`\Delta t` is reached, with :math:`m` denoting the Hermes-3 solver step
index. For steady-state mean-field problems, Hermes-3 uses the
backward Euler method with the PETSc SNES solver, giving the following formula
for the ion density at the next solver step :math:`m+1`:

.. math::
   :label: vantage-hermes-discretisation

   \frac{n_i^{m+1} - n_i^{m}}{\delta t_m} &= - \nabla \cdot \Gamma_i^{m+1} + S_V^k \\
   n_i^{m+1} &= n_i^{m} + \delta t_m \cdot \left( - \nabla \cdot \Gamma_i^{m+1} + S_V^k \right)

Summing :eq:`vantage-hermes-discretisation` over the entire coupling step from :math:`n_i^{m_k}` to
:math:`n_i^{m_{k+1}} = n_i^{k+1}`:

.. math::
   :label: vantage-hermes-sum

   n_i^{k+1} = n_i^{k}+\sum_{m=m_k}^{m_{k+1}-1} \delta t_m \left(- \nabla \cdot \Gamma _i ^{m+1} + S_V^{k}\right)

Since :math:`S_V` is constant over the plasma step and
:math:`\Delta t = \sum_{m=m_k}^{m_{k+1}-1} \delta t_m`, we can take it out of the sum:

.. math::
   :label: vantage-hermes-sum-source

   n_i^{k+1} = n_i^{k}+  \sum_{m=m_k}^{m_{k+1}-1} \delta t_m \left(- \nabla \cdot \Gamma _i ^{m+1}\right) + \Delta t \cdot  S_V^k

It is important that the coupling satisfies a particle balance. The ion density
domain integral :math:`N_i = \int n_i \, dV` evolves as:

.. math::
   :label: vantage-ion-balance

   N_i^{k+1} = N_i^k + \sum_{m=m_k}^{m_{k+1}-1} \delta t_m \int - \nabla \cdot \Gamma _i ^{m+1} \, dV + \Delta t \cdot \int S_V^k \, dV

Assuming no fluxes through the boundary, the transport term falls out, leaving
just the source integral:

.. math::
   :label: vantage-ion-balance-closed

   N_i^{k+1} = N_i^k + \Delta t \cdot \int S_V^k \, dV

Time discretisation in VANTAGE
------------------------------

VANTAGE evolves its neutral population over equally sized substeps
:math:`\delta t` from :math:`N_n^{j_k}` to :math:`N_n^{j_{k+1}}` until the
coupling timestep :math:`\Delta t` is reached, with :math:`j` denoting the
VANTAGE substep index. Within each VANTAGE substep, the next neutral particle count
:math:`N_n^{j+1}` is:

.. math::
   :label: vantage-neutral-substep

   N_n^{j+1} = N_n^{j} - \delta t \int  S_V^j  \, dV

Here :math:`S_V = S_\mathrm{rec} + S_\mathrm{iz}` is the total particle source. By
convention, a positive value is a plasma particle source and a neutral particle
sink. VANTAGE averages the substep sources over the coupling step:

.. math::
   :label: vantage-source-average

   S_V^k = \frac{1}{\Delta t} \sum_{j=j_k}^{j_{k+1}-1} \delta t \cdot S_V^j

Summing :eq:`vantage-neutral-substep` over the coupling step and using
:eq:`vantage-source-average` gives the neutral count at the next coupling time,
:math:`N_n^{j_{k+1}} = N_n^{k+1}`:

.. math::
   :label: vantage-neutral-balance

   N_n^{k+1} = N_n^{k} - \Delta t \int S_V^k \, dV

Particle balance
----------------

Adding :eq:`vantage-ion-balance-closed` and :eq:`vantage-neutral-balance`
cancels the VANTAGE source:

.. math::
   :label: vantage-total-balance

   N_i^{k+1} + N_n^{k+1} = N_i^k + N_n^k

The coupling therefore conserves the total particle count over each coupling
step, with ions and neutrals compared at the same coupling time. This is the basis
of the integrated test ``vantage-iz-rec-balance``.
