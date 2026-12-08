// Host harness: runs the REAL firmware protocol core (orion_body_proto.h)
// over stdin/stdout so tests can drive it like a serial port.
//
// stdin lines:
//   @<ms>                 set the clock
//   #rc <steer> <throttle> | #rc lost
//   #estop <0|1>          E_STOP sense level (sim is built with sense fitted
//                         when argv[1] == "fitted")
//   #tick                 run one control step and print telemetry
//   #reboot <session_hex> simulate a Uno reset (new session, boot line)
//   anything else         a serial command line, handled as the Uno would
#include "../orion_body_uno_v2/orion_body_proto.h"
#include <iostream>
#include <string>

int main(int argc, char **argv) {
  bool fitted = argc > 1 && std::string(argv[1]) == "fitted";
  uint32_t session = 0x1a2b3c4d;
  obp::State st;
  obp::init(st, session, fitted, 0);
  uint32_t now = 0;
  int steer = 0, throttle = 0;
  bool rc_lost = true;
  char out[obp::OUT_MAX];
  uint32_t next_session = 0x51000000;
  auto boot = [&]() {
    std::printf("boot orion-body-uno %s proto=2 session=%08lx reset=por\n", obp::FW_VERSION,
                (unsigned long)st.session);
  };
  boot();
  std::fflush(stdout);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line[0] == '@') {
      now = (uint32_t)std::stoul(line.substr(1));
    } else if (line.rfind("#rc ", 0) == 0) {
      std::string rest = line.substr(4);
      if (rest == "lost") { rc_lost = true; }
      else { rc_lost = false; std::sscanf(rest.c_str(), "%d %d", &steer, &throttle); }
    } else if (line.rfind("#estop ", 0) == 0) {
      obp::on_estop_sense(st, line.substr(7) == "1", ++next_session);
    } else if (line == "#tick") {
      obp::step(st, steer, throttle, rc_lost, now);
      obp::telemetry(st, now, out, sizeof(out));
      std::printf("%s\n", out);
    } else if (line.rfind("#reboot ", 0) == 0) {
      uint32_t s = (uint32_t)std::stoul(line.substr(8), nullptr, 16);
      obp::init(st, s, fitted, 0);
      boot();
    } else {
      obp::LineBuf lb;
      obp::linebuf_init(lb);
      std::string with_nl = line + "\n";
      for (char c : with_nl) {
        int r = obp::linebuf_feed(lb, c);
        if (r == 1) {
          obp::handle_line(st, lb.buf, now, out, sizeof(out));
          if (out[0]) std::printf("%s\n", out);
        } else if (r == -1) {
          st.faults |= obp::FAULT_OVERFLOW;
          std::printf("err overflow\n");
        }
      }
    }
    std::fflush(stdout);
  }
  return 0;
}
