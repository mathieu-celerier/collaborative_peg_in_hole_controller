# CollabPegInHoleController — project context

## What this is for

An mc_rtc controller for **physical human–human collaborative peg-in-hole insertion** on a Kinova
arm, built to **collect demonstrations for training an imitation-learning policy**. The recording
pipeline is the deliverable, not a side feature.

Two people work on the robot at the same time, on opposite sides of the F/T sensor:

| | Who | Acts on | Observed through |
|---|---|---|---|
| **Person A** | the *demonstrator* | the robot **body**, upstream of the F/T sensor | the joint-torque **residual** (`ExternalForcesObserver`) — the F/T sensor cannot see them |
| **Person B** | the *collaborator* | the **piece** held at the end effector, downstream of the sensor | the **F/T sensor** wrench (`EEForceSensor`, Bota, fed by `RosForceSensor` on the real robot) |

Person B holds/guides the piece; person A operates the robot by hand-guiding its body so the piece
reaches the peg. The end goal is to **train a policy that replaces person A**: the robot takes over
the demonstrator's role and performs the insertion in collaboration with person B. That is why the
two interaction channels are kept separate in the logs — the policy's inputs come from person B's
channel plus the robot state, and its targets come from what person A did.

`EF_Estimator::getResidualOnly` / `getFTSensorTorques` / `getExternalTorques` come from a fork,
`mathieu-celerier/mc_external_forces_observer@topic/residual-datastore-accessors`: upstream
(`isri-aist`) logs all three signals but exposes none of them on the datastore. The fork adds
only those three getters. Do not push to `isri-aist`.

The `collab_ext_wrench` entry is the only signal that sees *both* people: it maps the estimator's
fused external joint torques back to a task-space wrench at the tool frame.

## Controller shape

FSM in `src/states/`; transitions are requested by the operator (GUI `{Collab, Mode}` or gamepad)
and listed in `etc/CollabPegInHoleController.in.yaml`:

- **Initial** — stiff, position-controlled homing/setup; estimator feedback off.
- **Compliant** — torque control by default, or an admittance over position control
  (`compliant_control_mode`); both people can hand-guide simultaneously. `updateDualCompliance()`
  runs every tick: above `dual_force_enter` on the (smoothed) trigger wrench the end-effector
  stiffness ramps to ~0 so the piece floats; below `dual_force_exit` it re-stiffens and holds
  (hysteresis + low-pass + moving average + gain ramp, to stop chatter).
- **Align** — holds the plate over a training seat for fixture alignment (`align` in the yaml).
- **Deinsert** — lifts the plate after a successful episode (`deinsert` in the yaml).

## Recording workflow

GUI tab `{Collab, Episode}`: **Start episode** → perform the insertion → **Mark success/failure** →
**Stop episode**. This writes markers into the ordinary mc_rtc session log
(`collab_recording`, `collab_episode_id`, `collab_episode_outcome`, `collab_episode_tick`); the
outcome is *sticky* for the whole episode. `scripts/extract_episodes.py` slices the log on those
markers into one `.npz` per demonstration. See `README.md` for the operator-facing version.

Two things that do **not** work for per-episode log files, both verified by trying them:
- `Logger::open(file, dt, t)` emits no `KeyAddedEvent` for already-registered entries → the
  resulting `.bin` has data rows with no schema and **segfaults** `mc_bin_utils` / `mc_bin_to_flat`.
- `Logger::start(name, dt, resume=true)` re-declares the entries, but names the file from a
  **second-resolution** timestamp → a stop-then-start inside the same second silently truncates
  the episode that just finished.

Hence: one session log, segmented by markers.

## Gotchas worth remembering

- The per-robot config block is keyed on `robot().module().name` — `kinova_bota_peg_plate`, the
  snake_case variant string from mc_kinova, **not** the `MainRobotParams` name
  `KinovaBotaPegPlate`. A wrong key is skipped in silence and every value reverts to its C++
  default.
- Plugin config overrides must live in `etc/CollabPegInHoleController/plugins/<Plugin>.yaml`; a
  top-level key in the controller yaml is never read for plugin init.
- Without the `ExternalForcesObserver` there is no person-A channel at all and the compliant
  tasks get no force feedback (the controller warns once). It is an **observer**, configured
  inline in `ObserverPipelines`, not a global plugin — it replaced `mc_residual_estimation`'s
  `ExternalForcesEstimator`, keeping the same `EF_Estimator::` datastore prefix. The residual it
  reports is person A *alone*: the F/T torques enter its momentum integral as a known input, so
  person B is subtracted rather than mixed in. It also has no `ft_sensor_name` — it projects
  every force sensor on the robot.
- **The F/T calibration differs between the robot and the simulator**, and the wrong one silently
  disables gravity compensation. The hardware calibration includes the Bota's gain and home-pose
  tare; MuJoCo's sensors have neither. `applySimForceSensorCalibration()`, called from `reset()`,
  detects mc_mujoco by the `"<robot>::SetPDGains"` datastore call and loads mc_kinova's
  `calib/sim/<variant>/` on **both** `robot()` and `realRobot()` (the observer projects the latter's
  sensors). `MC_KINOVA_CALIB=sim` forces it for other consumers. See mc_kinova `calib/README.md`.
  Check: `collab_ft_wrench_norm_nograv` reads ~0 at rest **at more than one pose**; the wrong
  calibration also reads ~0 at the home pose, and ~6.6 elsewhere.
- **Entering Compliant can step `tau_ext_hat`.** `setEstimatorActive(true)` resets the observer,
  which zeroes the residual but not the F/T term. Any F/T reading at that instant (wrong
  calibration, sensor bias, or person B already holding the plate) steps into the QP in one tick;
  a ~4 Nm step made the arm diverge within ~25 ms. The calibration removes the phantom, not the
  discontinuity. Fix if it bites, in the fork's `resetMomentumObserver()`: pre-load
  `integralTerm_ = tau_ft / residualGain_` and `tau_momentum_observer_ = -tau_ft`.
- **A freed end-effector rings at ~90 Hz without the `tau_ext` low-pass.** The F/T sensor also reads
  the payload's inertia, and the compliant task feeds `tau_ext` back as acceleration, so the loop
  closes within one tick. Symptom: F/T swings of tens of N while the tool barely moves and
  `tauMomentumObserver` stays ~0, then an infeasible QP. `conditionExternalTorques()` filters it
  (`external_torque_filter_hz`, measurements in the yaml comment); recorded signals are read before
  the filter, so the dataset stays raw. If it rings again, lower the cutoff before touching the
  compliance vector. The filter is also what makes `ee_orientation_compliant: false` viable. Still to
  do: subtract the payload's dynamic reaction using the commanded `alphaD` and distal inertia.
- **A large `tau_ext` makes the QP infeasible; it does not overload the arm.** Symptom: QLD
  `fail code = 149`, `QP failed to run()`, then `Nan, Inf or huge value in QACC at DOF n`. The wrist
  goes first (joints 5-7: 9 N.m, against 39 N.m for 1-4). `conditionExternalTorques()` saturates the
  estimate at `max_external_torque_ratio` of each joint limit, on `robot()` *and* `realRobot()` and
  after `externalWrench_` is computed, so the dataset is not rewritten.
  `collab_tau_ext_clamped_dofs` shows when it acts.
  `DOF n` follows the scene's worldbody order, not the arm's: a free body such as the `ball` in
  `~/.config/mc_rtc/mc_mujoco/mc_mujoco.yaml` takes DOFs 0-5, so the arm starts at 6 and DOF 10 is
  joint_5.
- **Second route to infeasibility:** with `posture_compliant_stiffness: 0` and the end-effector gains
  near 0, an external force can wind up a nullspace motion (joints 1 and 3 counter-rotating) until
  it hits the joint velocity bounds. See `plugins/SimHumanPartner/SimHumanPartner.h`; the cure there
  was anchoring the partner's impedance at its hand. `posture_compliant_damping` is the blunt knob.

- Build/dev-loop details (nix, direnv, the fast `.superbuild` loop vs `direnv reload`, `git add -N`
  for new files) are in `DEVELOPMENT.md` — do not duplicate them here.
