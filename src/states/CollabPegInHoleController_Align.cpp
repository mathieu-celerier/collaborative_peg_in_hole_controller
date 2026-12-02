#include "CollabPegInHoleController_Align.h"

#include "../CollabPegInHoleController.h"

void CollabPegInHoleController_Align::configure(const mc_rtc::Configuration & config) {}

void CollabPegInHoleController_Align::start(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<CollabPegInHoleController &>(ctl_);
  ctl.switchToAlignState();
}

bool CollabPegInHoleController_Align::run(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<CollabPegInHoleController &>(ctl_);
  // Leaves only on request: the plate is held over the seat until the operator is done.
  ctl.updateAlign();
  if(ctl.requestedState() == "Initial")
  {
    output("GoToInitial");
    return true;
  }
  if(ctl.requestedState() == "Compliant")
  {
    output("GoToCompliant");
    return true;
  }
  return false;
}

void CollabPegInHoleController_Align::teardown(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<CollabPegInHoleController &>(ctl_);
  ctl.stopAlign();
}

EXPORT_SINGLE_STATE("CollabPegInHoleController_Align", CollabPegInHoleController_Align)
