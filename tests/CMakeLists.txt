file(
  GENERATE
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/etc/mc_rtc.yaml"
  INPUT "${CMAKE_CURRENT_SOURCE_DIR}/etc/mc_rtc.yaml")

set(MC_STATES_RUNTIME_INSTALL_PREFIX
    "$<TARGET_FILE_DIR:CollabPegInHoleController_Initial>")
configure_file("${PROJECT_SOURCE_DIR}/etc/CollabPegInHoleController.in.yaml"
               "${CMAKE_CURRENT_BINARY_DIR}/etc/CollabPegInHoleController.cmake.yaml")
file(
  GENERATE
  OUTPUT "$<TARGET_FILE_DIR:CollabPegInHoleController>/etc/CollabPegInHoleController.yaml"
  INPUT "${CMAKE_CURRENT_BINARY_DIR}/etc/CollabPegInHoleController.cmake.yaml")

if(MSVC AND _VCPKG_INSTALLED_DIR)
  set(VCPKG_INSTALL_PREFIX "${_VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_PREFIX}")
  # Only debug actually exists but we make sure it's first in that case
  set(CMAKE_MSVCIDE_RUN_PATH
      "${VCPKG_INSTALL_PREFIX}/\$(Configuration)/bin;${VCPKG_INSTALL_PREFIX}/bin;${CMAKE_MSVCIDE_RUN_PATH}"
  )
endif()

add_executable(test_controller main.cpp)
target_link_libraries(test_controller PUBLIC mc_rtc::mc_control
                                             CollabPegInHoleController)
target_include_directories(test_controller PRIVATE "${PROJECT_SOURCE_DIR}/src")
add_test(NAME test_controller
         COMMAND test_controller
                 ${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/etc/mc_rtc.yaml)

# Exercises the wire protocol against a live scripts/serve_policy.py. NOT registered with
# add_test: it needs a server and a GPU, so it cannot run in an ordinary `ctest`. Build it
# and run it by hand when the protocol changes on either side -- which is the only way to
# test framing, since a mock would only check this file's idea of the protocol against
# itself.
add_executable(test_remote_policy EXCLUDE_FROM_ALL test_remote_policy.cpp)
target_link_libraries(test_remote_policy PUBLIC CollabPegInHoleController)
target_include_directories(test_remote_policy PRIVATE "${PROJECT_SOURCE_DIR}/src")

# CueProtocol alone: schedule, screens per condition, the S-B switch, the UDP datagrams.
add_executable(test_cues test_cues.cpp)
target_link_libraries(test_cues PUBLIC CollabPegInHoleController)
target_include_directories(test_cues PRIVATE "${PROJECT_SOURCE_DIR}/src")
add_test(NAME test_cues COMMAND test_cues)

add_executable(test_gamepad test_gamepad.cpp)
target_link_libraries(test_gamepad PUBLIC CollabPegInHoleController)
target_include_directories(test_gamepad PRIVATE "${PROJECT_SOURCE_DIR}/src")
add_test(NAME test_gamepad COMMAND test_gamepad)
