#pragma once

#include <mc_control/fsm/State.h>

/** Fixture alignment: hold the plate over a training seat (see CollabPegInHoleController::requestAlign). */
struct CollabPegInHoleController_Align : mc_control::fsm::State
{

  void configure(const mc_rtc::Configuration & config) override;

  void start(mc_control::fsm::Controller & ctl) override;

  bool run(mc_control::fsm::Controller & ctl) override;

  void teardown(mc_control::fsm::Controller & ctl) override;
};
