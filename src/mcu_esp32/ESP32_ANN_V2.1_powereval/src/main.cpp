#include <Arduino.h>
#include <esp_timer.h>
#include <esp32-hal-cpu.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <cstring>
#include <limits>

#include "snn_model_data.h"

namespace {

constexpr size_t kTimesteps = 16;
constexpr size_t kFeatures = 64;
constexpr float kLeak = 0.875f;
constexpr uint8_t kAck = 0xAA;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "The serial input requires IEEE-754 binary32");

float tokens[kTimesteps][kFeatures];
size_t received = 0;
uint32_t benchmark_ms = 0;
uint8_t duration_bytes = 0;
bool receiving_duration = false;
bool trace_requested = false;
float trace_values[kTimesteps][4][snn_model::kWidth];

// Four 0xFF bytes are a binary32 NaN, outside the valid input domain.
constexpr unsigned char kPowerCommand[] = {0xff, 0xff, 0xff, 0xff};
constexpr unsigned long kSettleMs = 2000;
constexpr size_t kPowerChunkBytes = 256;
constexpr int64_t kYieldEveryUs = 100000;

template <size_t N>
float dot(const float (&weights)[N], const float (&values)[N]) {
  float total = 0.0f;
  for (size_t i = 0; i < N; ++i) {
    total += weights[i] * values[i];
  }
  return total;
}

template <bool Trace = false>
float infer() {
  using namespace snn_model;
  float membrane1[kWidth]{};
  float membrane2[kWidth]{};
  float voltage_total[kWidth]{};
#if SNN_HAS_SKIP
  float token_total[kFeatures]{};
#endif

  for (size_t t = 0; t < kTimesteps; ++t) {
    const auto &token = tokens[t];
    float normalized[kFeatures];
    for (size_t i = 0; i < kFeatures; ++i) {
      const float scaled = token[i] / kGain;
      normalized[i] = scaled < 0.0f ? 0.0f : (scaled > 5.0f ? 5.0f : scaled);
#if SNN_HAS_SKIP
      token_total[i] += normalized[i];
#endif
    }

    for (size_t neuron = 0; neuron < kWidth; ++neuron) {
      const float current = dot(kFc1Weight[neuron], normalized) + kFc1Bias[neuron];
      const float voltage = kLeak * membrane1[neuron] + current;
      membrane1[neuron] = voltage > 0.0f ? voltage : 0.0f;
      if (Trace) {
        trace_values[t][0][neuron] = voltage;
        trace_values[t][1][neuron] = membrane1[neuron];
      }
    }

    for (size_t neuron = 0; neuron < kWidth; ++neuron) {
      const float current = dot(kFc2Weight[neuron], membrane1) + kFc2Bias[neuron];
      const float voltage = kLeak * membrane2[neuron] + current;
      membrane2[neuron] = voltage > 0.0f ? voltage : 0.0f;
      voltage_total[neuron] += voltage;
      if (Trace) {
        trace_values[t][2][neuron] = voltage;
        trace_values[t][3][neuron] = membrane2[neuron];
      }
    }
  }

  for (float &voltage : voltage_total) {
    voltage /= kTimesteps;
  }
  float score = dot(kOutWeight[0], voltage_total) + kOutBias[0];

#if SNN_HAS_SKIP
  for (float &feature : token_total) {
    feature /= kTimesteps;
  }
  score += dot(kSkipWeight[0], token_total);
#endif

  return score;
}

void power_benchmark(uint32_t duration_ms) {
  Serial.print("SNN_POWER_START ");
  Serial.print(static_cast<unsigned long>(kSettleMs));
  Serial.print(' ');
  Serial.print(static_cast<unsigned long>(duration_ms));
  Serial.print(' ');
  Serial.println(static_cast<unsigned long>(getCpuFrequencyMhz()));
  Serial.flush();
  delay(kSettleMs);

  const int64_t start = esp_timer_get_time();
  int64_t now = start;
  int64_t last_yield = start;
  const int64_t deadline = start + static_cast<int64_t>(duration_ms) * 1000;
  unsigned long count = 0;
  float score = 0.0f;
  do {
    score = infer();
    // Keep each call observable and prevent hoisting it out of the loop.
    asm volatile("" : : "m"(score) : "memory");
    ++count;
    now = esp_timer_get_time();
    if (now < deadline && now - last_yield >= kYieldEveryUs) {
      vTaskDelay(1);  // Give the idle task time to run.
      now = esp_timer_get_time();
      last_yield = now;
    }
  } while (now < deadline);

  Serial.print("SNN_POWER_RESULT ");
  Serial.print(count);
  Serial.print(' ');
  Serial.print(static_cast<unsigned long>(now - start));
  Serial.print(' ');
  Serial.println(score, 7);
  Serial.write(kAck);
}

}  // namespace

void setup() {
  Serial.setRxBufferSize(sizeof(tokens));
  Serial.begin(500000);
}

void loop() {
  // Drain the receive buffer as bytes arrive. The full input need not fit in it.
  auto *bytes = reinterpret_cast<unsigned char *>(tokens);
  while (received < sizeof(tokens)) {
    const int byte = Serial.read();
    if (byte < 0) {
      return;
    }
    if (receiving_duration) {
      benchmark_ms |= static_cast<uint32_t>(byte) << (8 * duration_bytes++);
      if (duration_bytes == 4) {
        receiving_duration = false;
        if (benchmark_ms != 0 && (benchmark_ms < 1000 || benchmark_ms > 60000)) {
          benchmark_ms = 0;
          Serial.println("SNN_POWER_ERROR duration must be 1000 to 60000 ms");
          return;
        }
        trace_requested = benchmark_ms == 0;
        Serial.println("SNN_POWER_READY");
      }
      continue;
    }
    bytes[received++] = static_cast<unsigned char>(byte);
    if (received == sizeof(kPowerCommand) && benchmark_ms == 0 && !trace_requested
        && std::memcmp(bytes, kPowerCommand, sizeof(kPowerCommand)) == 0) {
      receiving_duration = true;
      duration_bytes = 0;
      received = 0;
    } else if ((benchmark_ms != 0 || trace_requested) && received < sizeof(tokens)
               && received % kPowerChunkBytes == 0) {
      Serial.print("SNN_POWER_RX ");
      Serial.println(static_cast<unsigned long>(received));
    }
  }

  if (benchmark_ms != 0) {
    const uint32_t duration_ms = benchmark_ms;
    benchmark_ms = 0;
    received = 0;
    power_benchmark(duration_ms);
    return;
  }

  Serial.print("SNN_CPU_MHZ ");
  Serial.println(static_cast<unsigned long>(getCpuFrequencyMhz()));

  const int64_t start = esp_timer_get_time();
  const float score = trace_requested ? infer<true>() : infer();
  const float prediction = snn_model::kTargetMean + 10.0f * score;
  const auto elapsed = static_cast<unsigned long>(esp_timer_get_time() - start);
  received = 0;

  if (trace_requested) {
    trace_requested = false;
    for (size_t t = 0; t < kTimesteps; ++t) {
      Serial.print("ANN_TRACE ");
      Serial.print(static_cast<unsigned long>(t));
      for (const auto &stage : trace_values[t]) {
        for (float value : stage) {
          Serial.print(' ');
          Serial.print(value, 9);
        }
      }
      Serial.println("");
    }
  }
  Serial.print("SNN_RESULT ");
  Serial.print(score, 7);
  Serial.print(' ');
  Serial.print(prediction, 7);
  Serial.print(' ');
  Serial.println(elapsed);
  Serial.write(kAck);
}
