/*
 * ESP32 signal-head driver for the adaptive traffic signal.
 *
 * The Raspberry Pi decides *what* every head shows; this board only lights the
 * LEDs, refuses unsafe states, and falls back to flashing amber if the Pi goes
 * quiet. It never decides timing itself and it can never latch a green.
 *
 * Board: ESP32-WROOM-32 DevKit (38-pin), USB to the Pi, 115200 baud.
 *
 * ---------------------------------------------------------------- wiring
 * Active high: GPIO -> 220R -> LED anode (long leg), cathode -> GND.
 *
 *             red   amber  green
 *   north     13    14     27
 *   east      21    22     23
 *   south     17    18     19
 *   west      26    25     16
 *
 * One approach is served at a time (north, east, south, west in turn), so at
 * most ONE head may ever show green or amber; the other three must be red.
 * That rule is enforced here, independently of the Pi.
 *
 * ---------------------------------------------------------------- protocol
 * One ASCII command per line, case-insensitive. Every command gets one reply.
 *
 *   SET N=G E=R S=R W=R   set all four heads at once (R, A or Y, G).
 *                         All four must be present. Replies OK, or ERR and
 *                         the previous state is kept.
 *   HB                    heartbeat: "I'm still here, keep showing that".
 *   FLASH                 go to flashing amber now (the Pi sends this on exit).
 *   STATUS                report mode and current aspects.
 *   PING                  replies PONG.
 *   TEST                  walk every lamp once. Only while not under control.
 *
 * SET also counts as a heartbeat; the Pi resends its current SET twice a second.
 *
 * ---------------------------------------------------------------- failsafe
 * No valid SET/HB for HEARTBEAT_TIMEOUT_MS -> flashing amber on every head.
 * When commands resume, all heads hold red for RECOVERY_ALL_RED_MS before the
 * commanded state is shown, so a green never appears straight out of a fault.
 * The board also boots into flashing amber and goes through the same all-red
 * recovery the first time the Pi talks to it.
 *
 * Try it from the Arduino serial monitor (115200, newline): STATUS, TEST, then
 * SET N=G E=R S=R W=R and watch it drop to flashing amber 2 s later.
 */

#include <Arduino.h>
#include <ctype.h>
#include <string.h>

static const uint32_t SERIAL_BAUD = 115200;
static const uint32_t HEARTBEAT_TIMEOUT_MS = 2000;
static const uint32_t RECOVERY_ALL_RED_MS = 3000;
static const uint32_t FLASH_HALF_PERIOD_MS = 500;   // 1 Hz flashing amber
static const uint32_t TEST_STEP_MS = 300;
static const size_t CMD_LINE_MAX = 96;

enum Lamp : uint8_t { LAMP_RED = 0, LAMP_AMBER = 1, LAMP_GREEN = 2, LAMP_DARK = 3 };
enum Mode : uint8_t { MODE_FAILSAFE, MODE_RECOVERING, MODE_NORMAL };

struct Head {
  char key;            // letter used in the protocol
  const char *name;
  uint8_t pins[3];     // red, amber, green
};

static const uint8_t HEAD_COUNT = 4;
static const Head HEADS[HEAD_COUNT] = {
  {'N', "north", {13, 14, 27}},
  {'E', "east",  {21, 22, 23}},
  {'S', "south", {17, 18, 19}},
  {'W', "west",  {26, 25, 16}},
};

static Lamp commanded[HEAD_COUNT] = {LAMP_RED, LAMP_RED, LAMP_RED, LAMP_RED};
static Lamp shown[HEAD_COUNT] = {LAMP_DARK, LAMP_DARK, LAMP_DARK, LAMP_DARK};
static bool shownValid = false;     // false forces the next write

static Mode mode = MODE_FAILSAFE;
static bool haveCommand = false;    // a valid SET since boot / since FLASH
static uint32_t lastValidMs = 0;
static uint32_t recoverUntil = 0;

static char line[CMD_LINE_MAX];
static size_t lineLen = 0;
static bool lineOverflow = false;

// ------------------------------------------------------------------ helpers

static char lampLetter(Lamp lamp) {
  switch (lamp) {
    case LAMP_RED: return 'R';
    case LAMP_AMBER: return 'A';
    case LAMP_GREEN: return 'G';
    default: return 'X';
  }
}

static const char *modeName(Mode m) {
  switch (m) {
    case MODE_FAILSAFE: return "FAILSAFE";
    case MODE_RECOVERING: return "RECOVERING";
    default: return "NORMAL";
  }
}

static int headIndex(char key) {
  for (uint8_t i = 0; i < HEAD_COUNT; i++) {
    if (HEADS[i].key == key) return i;
  }
  return -1;
}

static bool active(Lamp lamp) { return lamp == LAMP_AMBER || lamp == LAMP_GREEN; }

// The invariant: at most one head is non-red.
static bool conflicting(const Lamp lamps[HEAD_COUNT]) {
  uint8_t activeHeads = 0;
  for (uint8_t i = 0; i < HEAD_COUNT; i++) {
    if (active(lamps[i])) activeHeads++;
  }
  return activeHeads > 1;
}

// Light exactly one lamp (or none, for DARK) on one head. Pins going low are
// written before the pin going high, so two lamps are never lit together.
static void writeHead(uint8_t i, Lamp lamp) {
  for (uint8_t l = 0; l < 3; l++) {
    if (l != lamp) digitalWrite(HEADS[i].pins[l], LOW);
  }
  if (lamp != LAMP_DARK) digitalWrite(HEADS[i].pins[lamp], HIGH);
}

// Write a whole intersection state in two passes, so that even mid-update no
// moment exists where both axes are active:
//   1. every changing head goes quiet: straight to its new red/dark, or dark
//      for now if its new aspect is amber/green;
//   2. only then do the amber/green lamps come on.
// After pass 1 the only lit amber/green lamps are ones that are not changing,
// and those already belong to the new state.
static void writeAll(const Lamp lamps[HEAD_COUNT]) {
  if (shownValid && memcmp(lamps, shown, sizeof(shown)) == 0) return;

  for (uint8_t i = 0; i < HEAD_COUNT; i++) {
    if (shownValid && lamps[i] == shown[i]) continue;
    writeHead(i, active(lamps[i]) ? LAMP_DARK : lamps[i]);
  }
  for (uint8_t i = 0; i < HEAD_COUNT; i++) {
    if (active(lamps[i]) && !(shownValid && lamps[i] == shown[i])) {
      writeHead(i, lamps[i]);
    }
  }
  memcpy(shown, lamps, sizeof(shown));
  shownValid = true;
}

// The only path for a normal (non-failsafe) state. Refuses a conflict even
// though parseSet already rejected it: the check costs nothing.
static void show(const Lamp lamps[HEAD_COUNT]) {
  if (conflicting(lamps)) {
    const Lamp allRed[HEAD_COUNT] = {LAMP_RED, LAMP_RED, LAMP_RED, LAMP_RED};
    writeAll(allRed);
    return;
  }
  writeAll(lamps);
}

static void showAll(Lamp lamp) {
  Lamp lamps[HEAD_COUNT] = {lamp, lamp, lamp, lamp};
  show(lamps);
}

// Flashing amber on every head: the universal "signal out of service, proceed
// with caution" aspect. It is deliberately exempt from the one-head check, which
// exists to stop conflicting *right of way*; flashing amber grants none.
static void showFlash(bool on) {
  const Lamp lamps[HEAD_COUNT] = {on ? LAMP_AMBER : LAMP_DARK, on ? LAMP_AMBER : LAMP_DARK,
                                  on ? LAMP_AMBER : LAMP_DARK, on ? LAMP_AMBER : LAMP_DARK};
  writeAll(lamps);
}

static void printState(const char *prefix, const Lamp lamps[HEAD_COUNT]) {
  Serial.print(prefix);
  for (uint8_t i = 0; i < HEAD_COUNT; i++) {
    Serial.print(' ');
    Serial.print(HEADS[i].key);
    Serial.print('=');
    Serial.print(lampLetter(lamps[i]));
  }
}

// ------------------------------------------------------------------ commands

// "SET N=G E=R S=G W=R" -> lamps. Returns NULL on success, else the reason.
static const char *parseSet(char *args, Lamp out[HEAD_COUNT]) {
  bool seen[HEAD_COUNT] = {false, false, false, false};
  char *save = NULL;
  for (char *tok = strtok_r(args, " \t", &save); tok;
       tok = strtok_r(NULL, " \t", &save)) {
    if (strlen(tok) != 3 || tok[1] != '=') return "expected HEAD=LAMP, e.g. N=G";
    int i = headIndex(tok[0]);
    if (i < 0) return "unknown head (use N, E, S, W)";
    if (seen[i]) return "head given twice";
    switch (tok[2]) {
      case 'R': out[i] = LAMP_RED; break;
      case 'A':
      case 'Y': out[i] = LAMP_AMBER; break;
      case 'G': out[i] = LAMP_GREEN; break;
      default: return "unknown lamp (use R, A, G)";
    }
    seen[i] = true;
  }
  for (uint8_t i = 0; i < HEAD_COUNT; i++) {
    if (!seen[i]) return "all four heads (N E S W) are required";
  }
  if (conflicting(out)) return "conflict: more than one head green/amber";
  return NULL;
}

static void lampTest() {
  for (uint8_t i = 0; i < HEAD_COUNT; i++) {
    for (uint8_t l = 0; l < 3; l++) {
      Lamp lamps[HEAD_COUNT] = {LAMP_DARK, LAMP_DARK, LAMP_DARK, LAMP_DARK};
      lamps[i] = (Lamp)l;
      writeAll(lamps);
      delay(TEST_STEP_MS);
    }
  }
  shownValid = false;   // whatever the loop wants next gets written
}

static void handleLine(char *text, uint32_t now) {
  for (char *p = text; *p; p++) *p = toupper((unsigned char)*p);
  while (*text == ' ') text++;
  if (*text == '\0') return;

  char *args = strchr(text, ' ');
  if (args) *args++ = '\0';
  else args = text + strlen(text);

  if (strcmp(text, "SET") == 0) {
    Lamp next[HEAD_COUNT];
    memcpy(next, commanded, sizeof(next));
    const char *err = parseSet(args, next);
    if (err) {
      Serial.print("ERR ");
      Serial.println(err);
      return;
    }
    memcpy(commanded, next, sizeof(commanded));
    haveCommand = true;
    lastValidMs = now;
    Serial.println("OK");
  } else if (strcmp(text, "HB") == 0) {
    if (haveCommand) {
      lastValidMs = now;
      Serial.println("OK");
    } else {
      Serial.println("ERR no state yet, send SET first");
    }
  } else if (strcmp(text, "FLASH") == 0) {
    haveCommand = false;
    Serial.println("OK");
  } else if (strcmp(text, "PING") == 0) {
    Serial.println("PONG");
  } else if (strcmp(text, "STATUS") == 0) {
    Serial.print("STATUS mode=");
    Serial.print(modeName(mode));
    printState(" commanded", commanded);
    Serial.print(" last_cmd_ms=");
    Serial.println(haveCommand ? (now - lastValidMs) : 0);
  } else if (strcmp(text, "TEST") == 0) {
    if (mode != MODE_FAILSAFE) {
      Serial.println("ERR TEST only when not under control; send FLASH first");
      return;
    }
    lampTest();
    Serial.println("OK test done");
  } else {
    Serial.println("ERR unknown command (SET HB FLASH STATUS PING TEST)");
  }
}

static void readSerial(uint32_t now) {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (lineOverflow) {
        Serial.println("ERR line too long");
      } else {
        line[lineLen] = '\0';
        handleLine(line, now);
      }
      lineLen = 0;
      lineOverflow = false;
    } else if (lineLen < CMD_LINE_MAX - 1) {
      line[lineLen++] = c;
    } else {
      lineOverflow = true;
    }
  }
}

// ------------------------------------------------------------------ main

void setup() {
  for (uint8_t i = 0; i < HEAD_COUNT; i++) {
    for (uint8_t l = 0; l < 3; l++) {
      pinMode(HEADS[i].pins[l], OUTPUT);
      digitalWrite(HEADS[i].pins[l], LOW);
    }
  }
  Serial.begin(SERIAL_BAUD);
  Serial.println("READY esp32-signal v2 one-at-a-time heads=N,E,S,W");
}

void loop() {
  uint32_t now = millis();
  readSerial(now);

  bool linkAlive = haveCommand && (now - lastValidMs) < HEARTBEAT_TIMEOUT_MS;

  if (!linkAlive) {
    if (mode != MODE_FAILSAFE) {
      mode = MODE_FAILSAFE;
      Serial.println("FAILSAFE no command for 2 s, flashing amber");
    }
    showFlash(((now / FLASH_HALF_PERIOD_MS) % 2) == 0);
  } else if (mode == MODE_FAILSAFE) {
    mode = MODE_RECOVERING;
    recoverUntil = now + RECOVERY_ALL_RED_MS;
    Serial.println("RECOVERING all red before resuming");
    showAll(LAMP_RED);
  } else if (mode == MODE_RECOVERING && (int32_t)(now - recoverUntil) < 0) {
    showAll(LAMP_RED);
  } else {
    if (mode != MODE_NORMAL) {
      mode = MODE_NORMAL;
      Serial.println("NORMAL following the Pi");
    }
    show(commanded);
  }
}
