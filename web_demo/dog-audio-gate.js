"use strict";

// Same decision rule as code/dog_audio_gate.py. Scores are not probabilities.
globalThis.DogAudioGate = {
  decide(scores, labels, policy) {
    if (!Array.isArray(labels) || labels.length !== 521 || !scores.length || scores.length % 521) {
      throw new Error("Invalid sound-detector scores");
    }
    const peaks = new Float32Array(521);
    for (let i = 0; i < scores.length; i++) {
      const value = scores[i];
      if (!Number.isFinite(value) || value < -1e-6 || value > 1 + 1e-6) throw new Error("Invalid sound-detector scores");
      // Some ONNX sigmoid implementations round zero slightly below zero.
      peaks[i % 521] = Math.max(peaks[i % 521], Math.max(0, Math.min(1, value)));
    }
    const excluded = new Set([67, 68, 69, 70, 71, 72, 73, 74, 75, 81, 103]);
    let dog = 0;
    for (let i = 69; i <= 75; i++) dog = Math.max(dog, peaks[i]);
    let otherIndex = 0;
    for (let i = 0; i < 521; i++) {
      if (!excluded.has(i) && peaks[i] > peaks[otherIndex]) otherIndex = i;
    }
    const other = peaks[otherIndex];
    const accepted = dog >= policy.dog_threshold && dog >= policy.dominance_ratio * other;
    const strongOther = other >= policy.other_threshold && other >= 2 * dog;
    const status = accepted ? "dog_detected" : strongOther ? "non_dog" : "uncertain";
    let message = "Dog vocalization detected.";
    if (status === "non_dog") {
      message = otherIndex >= 76 && otherIndex <= 80
        ? "This sounds like a cat, not a dog. Dog affect analysis was skipped."
        : [85, 86].includes(otherIndex)
          ? "This sounds like a cow, not a dog. Dog affect analysis was skipped."
          : "This does not appear to be a dog vocalization. Dog affect analysis was skipped.";
    } else if (status === "uncertain") {
      message = "We could not confidently identify a dog vocalization. Try a clearer clip of one dog.";
    }
    return { status, message, detected_sound: status === "dog_detected" ? "Dog" : labels[otherIndex],
      dog_score: dog, other_score: other, model_id: policy.model_id,
      policy_id: policy.policy_id, scores_calibrated: false };
  },
};
