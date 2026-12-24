#include "Gamepad.h"

#include <cerrno>
#include <fcntl.h>
#include <linux/input-event-codes.h>
#include <linux/joystick.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace
{

constexpr int HatX = 0;
constexpr int HatY = 1;
constexpr int HatThreshold = 16384; // of 32767

int fromKeyCode(int code)
{
  using B = Gamepad::Button;
  switch(code)
  {
    case BTN_SOUTH: return static_cast<int>(B::Cross);
    case BTN_EAST: return static_cast<int>(B::Circle);
    case BTN_WEST: return static_cast<int>(B::Square);
    case BTN_NORTH: return static_cast<int>(B::Triangle);
    case BTN_TL: return static_cast<int>(B::L1);
    case BTN_TR: return static_cast<int>(B::R1);
    case BTN_TL2: return static_cast<int>(B::L2);
    case BTN_TR2: return static_cast<int>(B::R2);
    case BTN_SELECT: return static_cast<int>(B::Share);
    case BTN_START: return static_cast<int>(B::Options);
    case BTN_MODE: return static_cast<int>(B::PS);
    case BTN_THUMBL: return static_cast<int>(B::L3);
    case BTN_THUMBR: return static_cast<int>(B::R3);
    case BTN_DPAD_UP: return static_cast<int>(B::Up);
    case BTN_DPAD_DOWN: return static_cast<int>(B::Down);
    case BTN_DPAD_LEFT: return static_cast<int>(B::Left);
    case BTN_DPAD_RIGHT: return static_cast<int>(B::Right);
    default: return -1;
  }
}

} // namespace

Gamepad::~Gamepad()
{
  close();
}

void Gamepad::device(const std::string & path)
{
  if(path != path_)
  {
    close();
    path_ = path;
    nextTry_ = 0.0;
  }
}

void Gamepad::close()
{
  if(fd_ >= 0)
  {
    ::close(fd_);
  }
  fd_ = -1;
  name_.clear();
  held_.fill(false);
}

void Gamepad::open()
{
  fd_ = ::open(path_.c_str(), O_RDONLY | O_NONBLOCK);
  if(fd_ < 0)
  {
    return;
  }
  char name[128] = {0};
  name_ = ioctl(fd_, JSIOCGNAME(sizeof(name) - 1), name) >= 0 ? std::string(name) : path_;

  unsigned char nButtons = 0;
  unsigned char nAxes = 0;
  std::array<__u16, KEY_MAX - BTN_MISC + 1> btnmap{};
  std::array<__u8, ABS_CNT> axmap{};
  if(ioctl(fd_, JSIOCGBUTTONS, &nButtons) >= 0 && ioctl(fd_, JSIOCGAXES, &nAxes) >= 0
     && ioctl(fd_, JSIOCGBTNMAP, btnmap.data()) >= 0 && ioctl(fd_, JSIOCGAXMAP, axmap.data()) >= 0)
  {
    buttonMap_.assign(nButtons, -1);
    for(int i = 0; i < nButtons; ++i)
    {
      buttonMap_[i] = fromKeyCode(btnmap[i]);
    }
    axisMap_.assign(nAxes, -1);
    for(int i = 0; i < nAxes; ++i)
    {
      axisMap_[i] = axmap[i] == ABS_HAT0X ? HatX : axmap[i] == ABS_HAT0Y ? HatY : -1;
    }
  }
  else
  {
    // Not a joystick device that can describe itself: assume hid-playstation's DualShock 4.
    buttonMap_ = {fromKeyCode(BTN_SOUTH), fromKeyCode(BTN_EAST),   fromKeyCode(BTN_NORTH),  fromKeyCode(BTN_WEST),
                  fromKeyCode(BTN_TL),    fromKeyCode(BTN_TR),     fromKeyCode(BTN_TL2),    fromKeyCode(BTN_TR2),
                  fromKeyCode(BTN_SELECT), fromKeyCode(BTN_START), fromKeyCode(BTN_MODE),   fromKeyCode(BTN_THUMBL),
                  fromKeyCode(BTN_THUMBR)};
    axisMap_ = {-1, -1, -1, -1, -1, -1, HatX, HatY};
  }
  held_.fill(false);
}

std::vector<Gamepad::Button> Gamepad::poll(double now)
{
  std::vector<Button> pressed;
  if(fd_ < 0)
  {
    if(now < nextTry_)
    {
      return pressed;
    }
    nextTry_ = now + retryPeriod;
    open();
    if(fd_ < 0)
    {
      return pressed;
    }
  }
  js_event e;
  while(true)
  {
    const ssize_t n = ::read(fd_, &e, sizeof(e));
    if(n == static_cast<ssize_t>(sizeof(e)))
    {
      const bool init = (e.type & JS_EVENT_INIT) != 0;
      const int type = e.type & ~JS_EVENT_INIT;
      if(type == JS_EVENT_BUTTON)
      {
        setButton(e.number, e.value != 0, init, pressed);
      }
      else if(type == JS_EVENT_AXIS)
      {
        setAxis(e.number, e.value, init, pressed);
      }
      continue;
    }
    if(n < 0 && (errno == EAGAIN || errno == EINTR))
    {
      break;
    }
    // Unplugged (ENODEV), or the writer of a FIFO went away: wait for it to come back.
    close();
    nextTry_ = now + retryPeriod;
    break;
  }
  return pressed;
}

void Gamepad::setButton(int index, bool down, bool init, std::vector<Button> & pressed)
{
  if(index < 0 || index >= static_cast<int>(buttonMap_.size()) || buttonMap_[index] < 0)
  {
    return;
  }
  set(static_cast<Button>(buttonMap_[index]), down, init, pressed);
}

void Gamepad::setAxis(int index, int value, bool init, std::vector<Button> & pressed)
{
  if(index < 0 || index >= static_cast<int>(axisMap_.size()) || axisMap_[index] < 0)
  {
    return;
  }
  const bool lo = value <= -HatThreshold;
  const bool hi = value >= HatThreshold;
  if(axisMap_[index] == HatX)
  {
    set(Button::Left, lo, init, pressed);
    set(Button::Right, hi, init, pressed);
  }
  else
  {
    set(Button::Up, lo, init, pressed);
    set(Button::Down, hi, init, pressed);
  }
}

void Gamepad::set(Button b, bool down, bool init, std::vector<Button> & pressed)
{
  bool & h = held_[static_cast<std::size_t>(b)];
  if(down && !h && !init)
  {
    pressed.push_back(b);
  }
  h = down;
}

const char * Gamepad::name(Button b)
{
  static const char * names[] = {"Cross", "Circle", "Square", "Triangle", "L1", "R1", "L2", "R2", "Share",
                                 "Options", "PS", "L3", "R3", "Up", "Down", "Left", "Right"};
  const int i = static_cast<int>(b);
  return i >= 0 && i < NButtons ? names[i] : "?";
}
