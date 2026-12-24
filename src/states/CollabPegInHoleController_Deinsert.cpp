#include "CollabPegInHoleController_Deinsert.h"

#include "../CollabPegInHoleController.h"

void CollabPegInHoleController_Deinsert::configure(const mc_rtc::Configuration & config) {}

void CollabPegInHoleController_Deinsert::start(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<CollabPegInHoleController &>(ctl_);
  ctl.switchToDeinsertState();
}

bool CollabPegInHoleController_Deinsert::run(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<CollabPegInHoleController &>(ctl_);
  // The lift requests the next state itself when it is done or abandoned; the GUI buttons can
  // also cut it short.
  ctl.updateDeinsert();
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

void CollabPegInHoleController_Deinsert::teardown(mc_control::fsm::Controller & ctl_)
{
  auto & ctl = static_cast<CollabPegInHoleController &>(ctl_);
  ctl.stopDeinsert();
}

EXPORT_SINGLE_STATE("CollabPegInHoleController_Deinsert", CollabPegInHoleController_Deinsert)
