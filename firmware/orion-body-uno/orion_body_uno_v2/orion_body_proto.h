// orion_body_proto.h — Orion body Uno serial protocol v2 core logic.
//
// Pure C++ (no Arduino headers). The sketch orion_body_uno_v2.ino includes
// it, and the host test firmware/orion-body-uno/tests/obp_sim.cpp compiles
// the SAME code with g++ so CI and the Python runtime tests drive the real
// firmware rules, not a re-implementation.
//
// Protocol v2 (115200 8N1, newline-terminated lines):
//   Pi -> Uno
//     hello
//     stop
//     m <session_hex8> <seq> <cmd_id> <left> <right> <ttl_ms>
//   Uno -> Pi
//     boot orion-body-uno v2.2 proto=2 session=<hex8> reset=<por|ext|wdt|bod|other>
//     hello proto=2 fw=v2.2 session=<hex8> last_seq=<n> fault=<n> estop=<nf|ok|latched>
//     ok stop
//     ack m <seq> <cmd_id> <left> <right> <ttl_ms>
//     nak m <seq> <cmd_id> <parse|no_session|session|estop|replay|range>
//     t mode=<stop|rc|pi|estop> steer=.. throttle=.. left=.. right=.. seq=<last> session=<hex8> fault=<n> estop=<nf|ok|latched> up=<ms>
//     s dist=<cm|far|nf> line=<l>,<m>,<r> acc=<x>,<y>,<z>|nf gyr=<x>,<y>,<z>|nf volt=<n> up=<ms> x=<hex2>
//     err unknown | err overflow
//
// The "s" line (v2.2) is what the kit's own sensors read, one per loop, after the
// "t" line. It is a line of its own so a runtime that does not know it skips it:
// the "t" line did not change. It only reports. No rule in this file reads it.
//   dist  the front distance sensor, whole cm. far: nothing within 2 m.
//         nf: the sensor did not answer (not fitted, unplugged).
//   line  the three sensors under the nose, left, middle, right: raw 0..1023.
//         -1: that pin belongs to the E_STOP sense, so it was not read.
//   acc   milli-g, gyr degrees per second, in the motion chip's own axes.
//   volt  the raw reading of the kit's battery divider, 0..1023. Not volts.
//   x     every byte before " x=" xor-ed together. A line that lost a digit on the
//         wire still looks like a reading; this is how the reader knows.
//
// Safety rules enforced here:
//   * A command must name the current boot session. A reboot (USB reopen
//     resets the Uno) or an E_STOP engage rotates the session, so nothing
//     formed before it can ever drive.
//   * Pi motion needs "hello" first for the current session.
//   * seq must strictly increase within a session (replay / duplicate refused).
//   * Speeds and TTL are range-checked; out of range is refused, never clamped.
//     v2.1: the speed cap is the full analogWrite range (255). v2.0 capped at
//     120, and full stick at 120 barely moved the car (2026-12-25). The Pi
//     reads the cap from the fw version in the hello reply. The RC sticks
//     have their own scale, RC_MAX_SPEED (180).
//   * Commands expire at their TTL; expiry -> stop.
//   * RC sticks outside the deadzone always win and clear any Pi command.
//   * E_STOP latched (fitted sense only) -> STBY low, Pi command cleared,
//     session rotated. After release, RC must return to centre before it may
//     drive again, and the Pi must "hello" the new session.

#ifndef ORION_BODY_PROTO_H
#define ORION_BODY_PROTO_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace obp {

static const int PROTO_VERSION = 2;
static const char FW_VERSION[] = "v2.2";
// Raw analogWrite value. v2.0 was 120. The Pi runtime keeps 120 for a v2.0 Uno.
static const int MAX_SPEED = 255;
// Full RC stick, as a raw analogWrite value. Its own number, not MAX_SPEED:
// what the Pi may ask for and what the remote gives are set apart.
// v2.0 was 120, and Juniper reported that full stick "barely moved" the car
// (2026-12-25), so v2.1 gives 180. UNVERIFIED on the car until it is flashed
// and driven.
static const int RC_MAX_SPEED = 180;
static const long MIN_TTL_MS = 100;
static const long MAX_TTL_MS = 1000;
static const int CMD_ID_MAX = 16;
static const int LINE_MAX = 80;
static const int OUT_MAX = 160;

enum Mode { MODE_STOP = 0, MODE_RC = 1, MODE_PI = 2, MODE_ESTOP = 3 };

// Fault bits. Cleared when the Pi opens a session with "hello" (the hello
// reply carries them, so the runtime sees them before they clear).
static const uint8_t FAULT_OVERFLOW = 1;
static const uint8_t FAULT_WDT_RESET = 2;
static const uint8_t FAULT_BROWNOUT = 4;

struct State {
  bool estop_fitted;
  uint32_t session;
  bool session_open;
  uint32_t last_seq;
  char last_cmd_id[CMD_ID_MAX + 1];
  int pi_left;
  int pi_right;
  uint32_t pi_deadline_ms;
  bool pi_live;
  bool estop_latched;
  bool rc_rearm_needed;
  uint8_t faults;
  uint32_t estop_count;
  // last applied output (for telemetry)
  Mode mode;
  int steer;
  int throttle;
  int left;
  int right;
  bool stby;
};

inline void init(State &s, uint32_t session, bool estop_fitted, uint8_t boot_faults) {
  memset(&s, 0, sizeof(s));
  s.estop_fitted = estop_fitted;
  s.session = session ? session : 1u;
  s.faults = boot_faults;
  s.mode = MODE_STOP;
  s.stby = true;
}

inline void clear_pi(State &s) {
  s.pi_left = 0;
  s.pi_right = 0;
  s.pi_deadline_ms = 0;
  s.pi_live = false;
}

inline const char *estop_word(const State &s) {
  if (!s.estop_fitted) return "nf";
  return s.estop_latched ? "latched" : "ok";
}

inline const char *mode_word(Mode m) {
  switch (m) {
    case MODE_RC: return "rc";
    case MODE_PI: return "pi";
    case MODE_ESTOP: return "estop";
    default: return "stop";
  }
}

// Wrap-safe "a is before b" for millis().
inline bool before(uint32_t a, uint32_t b) { return (int32_t)(a - b) < 0; }

// Feed the E_STOP sense level. new_session is used if this is an engage edge.
inline void on_estop_sense(State &s, bool latched, uint32_t new_session) {
  if (!s.estop_fitted) return;
  if (latched && !s.estop_latched) {
    s.estop_latched = true;
    s.estop_count++;
    clear_pi(s);
    s.session = new_session ? new_session : (s.session + 1u);
    s.session_open = false;
    s.last_seq = 0;
    s.last_cmd_id[0] = 0;
    s.rc_rearm_needed = true;
  } else if (!latched && s.estop_latched) {
    s.estop_latched = false;  // twist-release; RC re-arm + new hello still required
  }
}

static inline bool parse_long(const char *tok, long &out) {
  if (!tok || !*tok) return false;
  char *end = 0;
  long v = strtol(tok, &end, 10);
  if (!end || *end != 0) return false;
  out = v;
  return true;
}

static inline bool parse_hex32(const char *tok, uint32_t &out) {
  if (!tok || !*tok || strlen(tok) > 8) return false;
  char *end = 0;
  unsigned long v = strtoul(tok, &end, 16);
  if (!end || *end != 0) return false;
  out = (uint32_t)v;
  return true;
}

static inline bool valid_cmd_id(const char *tok) {
  if (!tok) return false;
  size_t n = strlen(tok);
  if (n == 0 || n > (size_t)CMD_ID_MAX) return false;
  for (size_t i = 0; i < n; i++) {
    char c = tok[i];
    bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || c == '_';
    if (!ok) return false;
  }
  return true;
}

// Handle one complete command line. Writes one reply line (no newline) to out.
inline void handle_line(State &s, const char *line_in, uint32_t now_ms, char *out, size_t out_len) {
  char line[LINE_MAX + 1];
  strncpy(line, line_in, LINE_MAX);
  line[LINE_MAX] = 0;
  // trim trailing spaces / CR
  size_t n = strlen(line);
  while (n > 0 && (line[n - 1] == ' ' || line[n - 1] == '\r' || line[n - 1] == '\t')) line[--n] = 0;
  if (n == 0) { out[0] = 0; return; }

  if (strcmp(line, "stop") == 0) {
    clear_pi(s);
    snprintf(out, out_len, "ok stop");
    return;
  }
  if (strcmp(line, "hello") == 0) {
    uint8_t reported = s.faults;
    s.session_open = true;
    s.faults = 0;
    snprintf(out, out_len, "hello proto=%d fw=%s session=%08lx last_seq=%lu fault=%u estop=%s",
             PROTO_VERSION, FW_VERSION, (unsigned long)s.session, (unsigned long)s.last_seq,
             (unsigned)reported, estop_word(s));
    return;
  }
  if (line[0] == 'm' && (line[1] == ' ' || line[1] == 0)) {
    char *toks[8];
    int nt = 0;
    char *save = 0;
    for (char *t = strtok_r(line + 1, " ", &save); t && nt < 8; t = strtok_r(0, " ", &save)) toks[nt++] = t;
    uint32_t sess = 0;
    long seq = 0, left = 0, right = 0, ttl = 0;
    bool ok = nt == 6 && parse_hex32(toks[0], sess) && parse_long(toks[1], seq) && seq > 0 &&
              valid_cmd_id(toks[2]) && parse_long(toks[3], left) && parse_long(toks[4], right) &&
              parse_long(toks[5], ttl);
    const char *cid = (nt >= 3 && valid_cmd_id(toks[2])) ? toks[2] : "-";
    long seq_echo = (nt >= 2 && parse_long(toks[1], seq)) ? seq : 0;
    if (!ok) { snprintf(out, out_len, "nak m %ld %s parse", seq_echo, cid); return; }
    if (sess != s.session) { snprintf(out, out_len, "nak m %ld %s session", seq, cid); return; }
    if (!s.session_open) { snprintf(out, out_len, "nak m %ld %s no_session", seq, cid); return; }
    if (s.estop_latched) { snprintf(out, out_len, "nak m %ld %s estop", seq, cid); return; }
    if ((uint32_t)seq <= s.last_seq) { snprintf(out, out_len, "nak m %ld %s replay", seq, cid); return; }
    if (ttl < MIN_TTL_MS || ttl > MAX_TTL_MS || left < -MAX_SPEED || left > MAX_SPEED ||
        right < -MAX_SPEED || right > MAX_SPEED) {
      snprintf(out, out_len, "nak m %ld %s range", seq, cid);
      return;
    }
    s.last_seq = (uint32_t)seq;
    strncpy(s.last_cmd_id, cid, CMD_ID_MAX);
    s.last_cmd_id[CMD_ID_MAX] = 0;
    s.pi_left = (int)left;
    s.pi_right = (int)right;
    s.pi_deadline_ms = now_ms + (uint32_t)ttl;
    s.pi_live = true;
    snprintf(out, out_len, "ack m %ld %s %ld %ld %ld", seq, cid, left, right, ttl);
    return;
  }
  snprintf(out, out_len, "err unknown");
}

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// One control-loop step. steer/throttle are already scaled to +-RC_MAX_SPEED
// with deadzone applied; rc_lost when either pulse is missing/out of range.
inline void step(State &s, int steer, int throttle, bool rc_lost, uint32_t now_ms) {
  if (rc_lost) { steer = 0; throttle = 0; }
  bool rc_active = !rc_lost && (steer != 0 || throttle != 0);
  if (s.pi_live && !before(now_ms, s.pi_deadline_ms)) clear_pi(s);

  s.steer = steer;
  s.throttle = throttle;
  s.left = 0;
  s.right = 0;
  s.stby = true;

  if (s.estop_latched) {
    clear_pi(s);
    s.mode = MODE_ESTOP;
    s.stby = false;
    return;
  }
  if (s.rc_rearm_needed) {
    // After an E_STOP, nothing drives until RC sticks are centred (or TX off).
    if (!rc_active) s.rc_rearm_needed = false;
    clear_pi(s);
    s.mode = MODE_STOP;
    return;
  }
  if (rc_active) {
    clear_pi(s);
    s.left = clampi(throttle + steer, -RC_MAX_SPEED, RC_MAX_SPEED);
    s.right = clampi(throttle - steer, -RC_MAX_SPEED, RC_MAX_SPEED);
    s.mode = MODE_RC;
    return;
  }
  if (s.pi_live) {
    s.left = s.pi_left;
    s.right = s.pi_right;
    s.mode = MODE_PI;
    return;
  }
  s.mode = MODE_STOP;
}

inline void telemetry(const State &s, uint32_t now_ms, char *out, size_t out_len) {
  snprintf(out, out_len,
           "t mode=%s steer=%d throttle=%d left=%d right=%d seq=%lu session=%08lx fault=%u estop=%s up=%lu",
           mode_word(s.mode), s.steer, s.throttle, s.left, s.right, (unsigned long)s.last_seq,
           (unsigned long)s.session, (unsigned)s.faults, estop_word(s), (unsigned long)now_ms);
}

// ---- the kit's own sensors (v2.2) ----
static const int DIST_NOT_FITTED = -2;
static const int DIST_FAR = -1;
static const int LINE_NOT_READ = -1;
static const uint32_t ECHO_MAX_US = 12000;  // about 2 m there and back
static const uint32_t ECHO_HIGH_MAX_MS = 300;  // a sensor lets go of the line well before this

struct Senses {
  int dist_cm;     // 0.., DIST_FAR or DIST_NOT_FITTED
  int line[3];     // left, middle, right
  bool imu;        // the motion chip answered this time
  int acc_mg[3];
  int gyr_dps[3];
  int volt_raw;
};

// One ping of the distance sensor. rose: the echo line went high at all. fell: it came
// back down inside ECHO_MAX_US. A sensor that is there and sees nothing holds the line
// high for longer than that: far. A line that never rises has no sensor on it.
inline int dist_from_echo(bool rose, bool fell, uint32_t high_us) {
  if (!rose) return DIST_NOT_FITTED;
  if (!fell || high_us > ECHO_MAX_US) return DIST_FAR;
  return (int)(high_us / 58u);
}

// The echo line is already high when a ping is due, and has been for high_for_ms. A
// sensor that saw nothing holds it a while: far. With no sensor on it the pin's
// pull-up holds it for good: not fitted.
inline int dist_while_high(uint32_t high_for_ms) {
  return high_for_ms > ECHO_HIGH_MAX_MS ? DIST_NOT_FITTED : DIST_FAR;
}

// Raw 16-bit motion chip readings at +-2 g and +-500 degrees per second.
inline int raw_to_mg(int16_t v) { return (int)(((int32_t)v * 1000) / 16384); }
inline int raw_to_dps(int16_t v) { return (int)(((int32_t)v * 10) / 655); }

inline void senses_line(const Senses &q, uint32_t now_ms, char *out, size_t out_len) {
  char dist[8];
  if (q.dist_cm == DIST_NOT_FITTED) snprintf(dist, sizeof(dist), "nf");
  else if (q.dist_cm == DIST_FAR) snprintf(dist, sizeof(dist), "far");
  else snprintf(dist, sizeof(dist), "%d", q.dist_cm);
  char imu[56];
  if (q.imu) {
    snprintf(imu, sizeof(imu), "acc=%d,%d,%d gyr=%d,%d,%d", q.acc_mg[0], q.acc_mg[1], q.acc_mg[2], q.gyr_dps[0],
             q.gyr_dps[1], q.gyr_dps[2]);
  } else {
    snprintf(imu, sizeof(imu), "acc=nf gyr=nf");
  }
  snprintf(out, out_len, "s dist=%s line=%d,%d,%d %s volt=%d up=%lu", dist, q.line[0], q.line[1], q.line[2], imu,
           q.volt_raw, (unsigned long)now_ms);
  uint8_t x = 0;
  size_t n = 0;
  while (out[n]) x ^= (uint8_t)out[n++];
  snprintf(out + n, out_len - n, " x=%02x", (unsigned)x);
}

// Serial byte assembler. Returns true when line holds a complete line.
struct LineBuf {
  char buf[LINE_MAX + 1];
  int len;
  bool overflowed;
};

inline void linebuf_init(LineBuf &b) { b.len = 0; b.overflowed = false; b.buf[0] = 0; }

// Feed one byte. Returns 1 = complete line in b.buf, -1 = overflow (line
// discarded; caller reports "err overflow"), 0 = need more.
inline int linebuf_feed(LineBuf &b, char c) {
  if (c == '\r') return 0;
  if (c == '\n') {
    if (b.overflowed) { b.overflowed = false; b.len = 0; b.buf[0] = 0; return 0; }
    b.buf[b.len] = 0;
    b.len = 0;
    return 1;
  }
  if (b.overflowed) return 0;
  if (b.len >= LINE_MAX) { b.overflowed = true; b.len = 0; return -1; }
  b.buf[b.len++] = c;
  return 0;
}

}  // namespace obp

#endif
