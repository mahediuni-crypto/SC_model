---
aliases:
  - SC Model Map
  - Solenoid Model Architecture
tags:
  - project-map
  - superconducting-solenoid
---

# SC Model — Project Map

An Obsidian-friendly guide to the active code path, major classes, and the files
that connect them. The Mermaid diagram gives a component overview; the links
below open the corresponding source files in Obsidian.

## Start here

- [[main.py|`main.py` — application entry point]]
- [[data/reference_design.py|Reference design inputs]]
- [[geometry/solenoid_builder.py|Solenoid design and sizing]]
- [[solvers/conductor_field.py|Coupled field at the conductor]]
- [[solvers/magnetic_field.py|Solenoid magnetic-field solver]]

## Component relationship map

```mermaid
flowchart TD
    Main["main.py — main()"]

    Ref["reference_design.py<br/>build_reference_conductor()"]
    Material["materials.py<br/>HTSTape"]
    Cable["conductors.py<br/>TapeStack + StackedSlotCable"]
    Coil["coils.py<br/>PancakeLayer + Solenoid"]
    Geometry["solenoid_builder.py<br/>SolenoidBuilder"]
    DP["double_pancake.py<br/>DoublePancake"]

    CableField["cable_cross_section.py<br/>CableCrossSectionFieldSolver"]
    Coupled["conductor_field.py<br/>ConductorFieldSolver"]
    BField["magnetic_field.py<br/>BFieldSolver"]
    Inductance["inductance.py<br/>InductanceSolver"]
    ACLoss["ac_loss.py<br/>DoublePancakeACLossSolver"]
    Cooling["cooling.py<br/>HeliumCoolingSolver"]
    Results["solutions.py<br/>field + inductance result records"]
    Plots["visualization/<br/>geometry and field plots"]

    Main --> Ref
    Ref --> Material
    Ref --> Cable
    Cable --> Material
    Geometry --> Cable
    Geometry --> Coil
    Geometry --> Coupled
    Geometry --> BField
    Geometry --> Results
    Main --> Geometry
    Main --> CableField
    Main --> Coupled
    Main --> DP
    Main --> ACLoss
    Main --> Cooling
    Main --> Inductance
    Main --> BField
    Main --> Plots
    Coil --> Cable
    DP --> Coil
    CableField --> Cable
    Coupled --> CableField
    Coupled --> BField
    ACLoss --> DP
    ACLoss --> Coupled
    Cooling --> ACLoss
    Inductance --> BField
    Inductance --> Results
    BField --> Results
```

## Active runtime, step by step

1. **Create the conductor model.** `main()` calls
   [[data/reference_design.py|`build_reference_conductor()`]]. It constructs an
   [[data/materials.py|`HTSTape`]] and uses
   [[data/conductors.py|`StackedSlotCable.sized_for_current()`]] to choose a
   stack and slot count that meet the requested current and fit the simplified
   cable geometry.
2. **Find a winding layout.** `SolenoidBuilder.solve_to_target_field()` in
   [[geometry/solenoid_builder.py|`solenoid_builder.py`]] evaluates candidate
   radial and axial turn counts at fixed current. For the active
   `peak_conductor` metric it ranks layouts by the sampled field on the
   innermost, near-equatorial turn and selects a candidate under the field
   limit where possible.
3. **Represent the winding.** The builder creates a
   [[data/coils.py|`Solenoid`]] containing individual `PancakeLayer` turns,
   each with a radius, axial position, cable, and transport current.
4. **Check cable capacity and its self-field.**
   `StackedSlotCable.critical_current()` checks the selected cable at the
   sizing temperature and achieved field. `CableCrossSectionFieldSolver` in
   [[solvers/cable_cross_section.py|`cable_cross_section.py`]] estimates the
   cable-only cross-sectional field at stack centers and inner edges.
5. **Compute the coupled conductor field.**
   [[solvers/conductor_field.py|`ConductorFieldSolver`]] samples points across
   each HTS stack. It combines the cable self-field with the solenoid field
   from the *other* turns (excluding the sample's own turn), then reports the
   largest sampled magnitude.
6. **Select the double pancake.**
   [[geometry/double_pancake.py|`DoublePancake.from_equatorial_rows()`]]
   identifies the two axial rows closest to the winding mid-plane. The
   conductor-field solver computes the coupled field for those turns for the
   double-pancake results.
7. **Compute transient AC loss and 1D cooling.**
   [[solvers/ac_loss.py|`DoublePancakeACLossSolver`]] computes time- and
   turn-resolved hysteresis (Awaji-Kajikawa ramp-up + slab return),
   Campbell-Wilson inter-tape coupling, and Cu/SS eddy losses across the
   trapezoidal pulse. [[solvers/cooling.py|`HeliumCoolingSolver`]] solves the
   coupled 1D transient supercritical-helium and solid-conductor energy
   equations across the symmetric two-branch double pancake and uses bisection
   to find the minimum mass flow meeting the 5 K temperature-margin requirement.
8. **Calculate inductance.**
   [[solvers/inductance.py|`InductanceSolver`]] calculates pairwise turn
   inductances and returns an `InductanceSolution`.
9. **Save and visualize outputs.** `main()` writes the inductance matrix and
   double-pancake field samples to CSV, builds a background solenoid field map,
   and calls the plotting functions in
   [[visualization/geometry_plots.py|`geometry_plots.py`]] and
   [[visualization/field_plots.py|`field_plots.py`]].

## Class and component index

### Inputs and physical data

| Class / component | Responsibility | Source |
|---|---|---|
| `HTSTape` | Tape dimensions and field/temperature-dependent critical-current model. | [[data/materials.py]] |
| `TapeStack` | Number and arrangement dimensions of tapes stacked into one slot. | [[data/conductors.py]] |
| `StackedSlotCable` | Cable slots, stack placement, jacket dimensions, clearance checks, and aggregate critical current. | [[data/conductors.py]] |
| `PancakeLayer` | One axisymmetric winding turn, carrying its cable, position, and current. | [[data/coils.py]] |
| `Solenoid` | Whole winding geometry and its ordered list of turns. | [[data/coils.py]] |
| `build_reference_conductor()` | Constructs the reference tape and cable from project constants. | [[data/reference_design.py]] |

### Geometry and design selection

| Class | Responsibility | Source |
|---|---|---|
| `SolenoidBuilder` | Builds turns and compares candidate geometries against a requested field metric. | [[geometry/solenoid_builder.py]] |
| `TargetFieldSolution` | Packages the chosen solenoid and its design summary. | [[geometry/solenoid_builder.py]] |
| `DoublePancake` | Identifies the two equatorial winding rows and their turn indices. | [[geometry/double_pancake.py]] |

### Field and electrical solvers

| Class | Responsibility | Source |
|---|---|---|
| `CableCrossSectionFieldSolver` | Computes local cable self-field from a grid of virtual current elements. | [[solvers/cable_cross_section.py]] |
| `StackField` | Stores one stack's center/inner-edge field results. | [[solvers/cable_cross_section.py]] |
| `ConductorFieldSolver` | Samples and combines solenoid and cable fields at conductor points. | [[solvers/conductor_field.py]] |
| `ConductorFieldSample` | Stores field components, magnitude, position, and turn/stack indices for one sample. | [[solvers/conductor_field.py]] |
| `ConductorFieldSolution` | Holds samples and provides peak/per-turn queries. | [[solvers/conductor_field.py]] |
| `BFieldSolver` | Evaluates axisymmetric fields from circular loops; supports point queries and r–z maps. | [[solvers/magnetic_field.py]] |
| `InductanceSolver` | Builds the turn-to-turn inductance matrix. | [[solvers/inductance.py]] |

### Loss, cooling, and result records

| Class | Responsibility | Source |
|---|---|---|
| `DoublePancakeACLossSolver` | Computes transient trapezoidal-cycle hysteresis, coupling, and Cu/SS eddy losses. | [[solvers/ac_loss.py]] |
| `DoublePancakeACLossSolution` | Stores mechanism/turn-resolved cycle energies, power waveforms, and subcritical ratios. | [[solvers/ac_loss.py]] |
| `HeliumCoolingSolver` | Solves 1D transient two-branch supercritical-He cooling and locates minimum feasible flow. | [[solvers/cooling.py]] |
| `CoolingSolution` | Stores minimum flow, 1D temperature/pressure/margin histories, and energy-balance checks. | [[solvers/cooling.py]] |
| `MagneticFieldSolution` | Stores r/z grids and `Br`, `Bz`, and `Bmag` arrays. | [[data/solutions.py]] |
| `InductanceSolution` | Stores the inductance matrix, total, eigenvalue range, and positive-definite check. | [[data/solutions.py]] |
| `ACLossSolver` / `ACLossSolution` | Generic full-solenoid loss implementation also present in the active AC-loss module; `main.py` uses the double-pancake solver. | [[solvers/ac_loss.py]] |

### Visualization and utilities

| Component | Responsibility | Source |
|---|---|---|
| `plot_geometry_overview()` | Cable and solenoid geometry figures. | [[visualization/geometry_plots.py]] |
| `plot_bfield()` | Background field map and field-line plot. | [[visualization/field_plots.py]] |
| `plot_double_pancake_field()` | Field summary by CICC in the selected two rows. | [[visualization/field_plots.py]] |
| Physical constants | Shared constants such as vacuum permeability `MU0`. | [[utils/constants.py]] |
| Elliptic-integral helpers | Shared mathematical helper functions. | [[utils/math_utils.py]] |

## Modeling notes

- `BFieldSolver` models each virtual filament as an axisymmetric circular loop
  and uses elliptic-integral expressions for its radial and axial field
  components. Contributions from filaments and turns are summed.
- Filament-grid sizes and sample-grid sizes are **numerical discretizations**.
  They do not describe counts of physical tape conductors.
- The current distribution in the cable is simplified as uniform sharing among
  slots and uniform distribution over each modeled stack. It is not a
  strand-by-strand or tape-by-tape current-sharing simulation.
- The coupled field peak is the maximum over sampled conductor points, not a
  continuous maximization over every point in the winding.
- The map produced by `BFieldSolver.compute()` is the solenoid background
  field. The coupled conductor result additionally includes the local cable
  self-field.
- AC loss models homogenized-stack hysteresis, Campbell-Wilson inter-tape
  coupling, and Cu/SS eddy currents over the trapezoidal pulse; 1D transient
  cooling models symmetric two-branch supercritical helium flow with CoolProp
  properties, Gnielinski convection, Wiedemann-Franz axial conduction, and
  Darcy-Weisbach pressure drop (excluding inter-pancake joints and 3D current
  redistribution).

## Supporting and historical areas

- [[Lab_Data/HTS_Design.txt|`Lab_Data/`]] contains measured/reference data used
  by the project.
- [[Source/|`Source/`]] contains background papers, reports, and presentations.
- `solvers/*_old.py` files are historical alternatives; they are not imported
  by the active `main.py` path.
- The root-level CSV and image outputs are generated by `main.py`; they are
  results, not source modules.
