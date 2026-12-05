// XIAO ESP32-S3 Sense as dog-follow's camera, over its USB-C cable.
//
// It speaks the same few lines as the Grove Vision AI V2 that dog-follow already reads,
// so the laptop side needs no new parser:
//   idle:          "INIT@STAT\n" twice a second (the laptop waits for it after opening)
//   AT+SAMPLE=-1   start: one line per frame, {"type":1,"name":"SAMPLE","data":{"image":"<base64 JPEG>"}}
//   AT+INVOKE...   same as AT+SAMPLE
//   AT+BREAK       stop
//   AT+NAME?       {"name":"NAME","data":"XIAO ESP32S3 Sense"}
//
// The same lines go over USB and, with wifi_secrets.h, over TCP port 3333 on the XIAO
// (flybrain-cam.local). Over USB it also prints "WIFI <ip>:3333" twice a second while idle.
//
// Build and flash (from the repo root):
//   arduino-cli compile --upload -p /dev/cu.usbmodem101 \
//     --fqbn esp32:esp32:XIAO_ESP32S3:PSRAM=opi firmware/xiao-esp32s3/xiao_cam

#include "esp_camera.h"
#include "mbedtls/base64.h"

// CAMERA_MODEL_XIAO_ESP32S3 pins (Seeed wiki)
static camera_config_t cam_config() {
  camera_config_t c = {};
  c.pin_pwdn = -1; c.pin_reset = -1; c.pin_xclk = 10;
  c.pin_sccb_sda = 40; c.pin_sccb_scl = 39;
  c.pin_d7 = 48; c.pin_d6 = 11; c.pin_d5 = 12; c.pin_d4 = 14;
  c.pin_d3 = 16; c.pin_d2 = 18; c.pin_d1 = 17; c.pin_d0 = 15;
  c.pin_vsync = 38; c.pin_href = 47; c.pin_pclk = 13;
  c.xclk_freq_hz = 20000000;
  c.ledc_timer = LEDC_TIMER_0; c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_QVGA;  // 320x240: plenty for a colour patch, ~8-15 kB a frame
  c.jpeg_quality = 14;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;  // always the newest frame, never a stale queue
  return c;
}

// Wi-Fi is optional: copy wifi_secrets.example.h to wifi_secrets.h (git-ignored) and fill it in.
#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#include <ESPmDNS.h>
#include <WiFi.h>
#define HAVE_WIFI 1
static WiFiServer server(3333);  // dog-follow: --camera-port socket://flybrain-cam.local:3333
static WiFiClient client;
#endif

static bool cam_ok = false;
static Stream *out = nullptr;  // the link that sent AT+SAMPLE; nullptr = idle
static uint8_t *buf = nullptr;
static const size_t BUF_CAP = 160 * 1024;
static const char HEAD[] = "{\"type\":1,\"name\":\"SAMPLE\",\"data\":{\"image\":\"";
static const char TAIL[] = "\"}}\n";

static void handle(const String &cmd, Stream *from) {
  if (cmd.startsWith("AT+SAMPLE") || cmd.startsWith("AT+INVOKE")) out = from;
  else if (cmd.startsWith("AT+BREAK")) { if (out == from) out = nullptr; }
  else if (cmd.startsWith("AT+NAME?")) from->print("{\"name\":\"NAME\",\"data\":\"XIAO ESP32S3 Sense\"}\n");
}

static void read_commands(Stream *s, String &line) {
  while (s->available()) {
    char ch = s->read();
    if (ch == '\r' || ch == '\n') { if (line.length()) handle(line, s); line = ""; }
    else if (line.length() < 64) line += ch;
  }
}

void setup() {
  Serial.setTxBufferSize(16 * 1024);
  Serial.begin(921600);  // USB CDC: the baud is ignored
  buf = (uint8_t *)ps_malloc(BUF_CAP);
  camera_config_t c = cam_config();
  cam_ok = esp_camera_init(&c) == ESP_OK && buf != nullptr;
#ifdef HAVE_WIFI
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // power save adds 100+ ms of jitter per frame
  WiFi.setHostname("flybrain-cam");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  server.begin();
  server.setNoDelay(true);
#endif
}

static void idle_tick(Stream *s) {
  static uint32_t last = 0;
  if (millis() - last < 500) return;
  last = millis();
  if (!cam_ok) { s->print("ERROR camera init failed (is the Sense board attached?)\n"); return; }
  s->print("INIT@STAT\n");
#ifdef HAVE_WIFI
  static bool mdns = false;
  if (WiFi.status() == WL_CONNECTED) {
    if (!mdns) mdns = MDNS.begin("flybrain-cam");
    Serial.printf("WIFI %s:3333\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.printf("WIFI connecting to %s (status %d)\n", WIFI_SSID, WiFi.status());
    static bool scanned = false;
    if (!scanned && millis() > 15000) {  // still not on: list what the XIAO can hear (2.4 GHz only)
      scanned = true;
      WiFi.disconnect();
      int n = WiFi.scanNetworks();
      Serial.printf("WIFI scan: %d networks\n", n);
      for (int i = 0; i < n; i++)
        Serial.printf("WIFI seen \"%s\" ch %d rssi %d\n", WiFi.SSID(i).c_str(), WiFi.channel(i), WiFi.RSSI(i));
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
  }
#endif
}

void loop() {
  static String usb_line;
  read_commands(&Serial, usb_line);
#ifdef HAVE_WIFI
  static String net_line;
  if (server.hasClient()) {  // newest laptop wins
    if (out == &client) out = nullptr;
    client.stop();
    client = server.accept();
    client.setNoDelay(true);
    net_line = "";
  }
  if (client && !client.connected()) { if (out == &client) out = nullptr; client.stop(); }
  if (client) read_commands(&client, net_line);
#endif
  if (!cam_ok || out == nullptr) {
    idle_tick(&Serial);
#ifdef HAVE_WIFI
    if (client) idle_tick(&client);
#endif
    delay(5);
    return;
  }
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) return;
  // one buffer, one write: a JSON line per frame, so Wi-Fi sends few large packets
  const size_t h = sizeof(HEAD) - 1, t = sizeof(TAIL) - 1;
  size_t n = 0;
  memcpy(buf, HEAD, h);
  int rc = mbedtls_base64_encode(buf + h, BUF_CAP - h - t, &n, fb->buf, fb->len);
  esp_camera_fb_return(fb);
  if (rc != 0) return;  // frame too big for the buffer: skip it
  memcpy(buf + h + n, TAIL, t);
  out->write(buf, h + n + t);
}
