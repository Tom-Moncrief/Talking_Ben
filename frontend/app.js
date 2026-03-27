const sessionId = crypto.randomUUID();
const state = {
  recording: false,
  phoneMode: false,
  repeatMode: false,
  mediaRecorder: null,
  audioChunks: [],
  browserRecognition: null,
  browserRecognitionAvailable: false,
  subtitleEnabled: true,
  muted: false,
  sttReady: false,
  accent: "bristolian",
  voiceMode: "base",
  phoneRingUrl: null,
  sceneAnimation: "idle",
};

const el = {
  body: document.body,
  statusText: document.getElementById("statusText"),
  backendStatus: document.getElementById("backendStatus"),
  captionText: document.getElementById("captionText"),
  messages: document.getElementById("messages"),
  chatForm: document.getElementById("chatForm"),
  chatInput: document.getElementById("chatInput"),
  micButton: document.getElementById("micButton"),
  phoneButton: document.getElementById("phoneButton"),
  repeatButton: document.getElementById("repeatButton"),
  resetButton: document.getElementById("resetButton"),
  subtitleToggle: document.getElementById("subtitleToggle"),
  muteToggle: document.getElementById("muteToggle"),
  accentSelect: document.getElementById("accentSelect"),
  voiceModeSelect: document.getElementById("voiceModeSelect"),
  audioPlayer: document.getElementById("audioPlayer"),
  sceneFrame: document.getElementById("sceneFrame"),
};

function sanitizeCharacterText(text) {
  return text
    .replace(/\*+([^*]+)\*+/g, "$1")
    .replace(/_+([^_]+)_+/g, "$1")
    .replace(/\*/g, "")
    .replace(/_/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function setState(nextState) {
  if (el.body) {
    el.body.dataset.state = nextState;
  }
}

function setSceneAnimation(animation = "idle") {
  state.sceneAnimation = animation || "idle";
  if (el.body) {
    el.body.dataset.animation = state.sceneAnimation;
  }
}

function setPhoneMode(enabled) {
  state.phoneMode = enabled;
  if (el.body) {
    el.body.dataset.phone = enabled ? "on" : "off";
  }
  if (el.phoneButton) {
    el.phoneButton.textContent = enabled ? "Hang up" : "Call Ben";
  }
}

function setSceneParallax(xRatio, yRatio) {
  if (!el.sceneFrame) {
    return;
  }
  const x = Math.max(-1, Math.min(1, xRatio));
  const y = Math.max(-1, Math.min(1, yRatio));
  el.sceneFrame.style.setProperty("--px", x.toFixed(3));
  el.sceneFrame.style.setProperty("--py", y.toFixed(3));
  el.sceneFrame.style.setProperty("--tilt-x", `${(x * 4.4).toFixed(2)}deg`);
  el.sceneFrame.style.setProperty("--tilt-y", `${(y * 2.6).toFixed(2)}deg`);
  el.sceneFrame.style.setProperty("--head-turn", (x * 5.5).toFixed(2));
  el.sceneFrame.style.setProperty("--head-lift", (-y * 3.5).toFixed(2));
}

function updateCaption(text, statusText = null) {
  const cleaned = sanitizeCharacterText(text);
  if (state.subtitleEnabled && el.captionText) {
    el.captionText.textContent = cleaned;
  }
  if (statusText && el.statusText) {
    el.statusText.textContent = statusText;
  }
}

function createMessageNode(role) {
  if (!el.messages) {
    return null;
  }
  const item = document.createElement("div");
  item.className = `message ${role}`;

  const body = document.createElement("div");
  body.className = "message-body";
  item.appendChild(body);

  const meta = document.createElement("div");
  meta.className = "message-meta";
  item.appendChild(meta);

  item._body = body;
  item._meta = meta;
  el.messages.appendChild(item);
  el.messages.scrollTop = el.messages.scrollHeight;
  return item;
}

function setMessageText(node, text) {
  if (!node?._body) {
    return;
  }
  const cleaned = node.classList.contains("assistant") ? sanitizeCharacterText(text) : text;
  node._body.textContent = cleaned;
}

function setMessageMeta(node, metaText = "") {
  if (!node?._meta) {
    return;
  }
  node._meta.textContent = metaText;
  node._meta.hidden = !metaText;
}

function appendMessage(role, text, metaText = "") {
  const item = createMessageNode(role);
  if (!item) {
    return null;
  }
  setMessageText(item, text);
  setMessageMeta(item, metaText);
  return item;
}

async function fetchStatus() {
  const response = await fetch("/api/status");
  const payload = await response.json();
  state.sttReady = payload.stt_ready;
  state.phoneRingUrl = payload.predone_phone_ring || null;
  state.accent = payload.default_accent || state.accent;
  state.voiceMode = payload.default_voice_mode || state.voiceMode;
  if (el.accentSelect) {
    el.accentSelect.value = state.accent;
  }
  if (el.voiceModeSelect) {
    el.voiceModeSelect.value = state.voiceMode;
    const fineTunedAvailable = Array.isArray(payload.voice_modes)
      ? payload.voice_modes.some((mode) => mode.id === "fine_tuned" && mode.available)
      : false;
    const fineTunedOption = el.voiceModeSelect.querySelector('option[value="fine_tuned"]');
    if (fineTunedOption) {
      fineTunedOption.disabled = !fineTunedAvailable;
      if (!fineTunedAvailable) {
        fineTunedOption.textContent = "Fine-tuned (missing)";
      }
    }
  }
  if (el.backendStatus) {
    el.backendStatus.textContent = `LLM: ${payload.model_ready ? "ready" : "lazy load"} | STT: ${payload.stt_backend} | TTS: ${payload.tts_backend}`;
  }
  updateCaption("Ben is in his chair. Try talking, calling, or poking him.", "Idle");
}

async function handleInteraction(action, context = "") {
  const response = await fetch("/api/interact", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, session_id: sessionId, context }),
  });
  if (!response.ok) {
    appendMessage("system", `Interaction failed: ${await response.text()}`);
    return;
  }

  const payload = await response.json();
  state.repeatMode = payload.repeat_mode;
  if (action === "phone_answer") {
    setPhoneMode(true);
  }
  if (action === "phone_hangup") {
    setPhoneMode(false);
  }

  setState("reacting");
  setSceneAnimation(payload.animation || "reacting");
  updateCaption(payload.caption, payload.next_state.replace("_", " "));
  appendMessage("assistant", payload.speak_text || payload.caption);
  if (payload.sound) {
    await playAudioUrl(payload.sound);
  } else if (payload.speak_text) {
    await speakText(payload.speak_text);
  }
  window.setTimeout(() => {
    setState(state.phoneMode ? "phone_active" : "idle");
    setSceneAnimation("idle");
  }, 520);
  if (el.repeatButton) {
    el.repeatButton.textContent = state.repeatMode ? "Repeat: on" : "Repeat mode";
  }
}

async function playAudioUrl(url) {
  if (state.muted || !url || !el.audioPlayer) {
    return false;
  }
  try {
    setState(state.phoneMode ? "phone_active" : "speaking");
    el.audioPlayer.src = url;
    await el.audioPlayer.play();
    return true;
  } catch (error) {
    console.error(error);
    return false;
  }
}

async function speakText(text) {
  const cleaned = sanitizeCharacterText(text);
  if (state.muted || !cleaned.trim()) {
    return;
  }

  try {
    const response = await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: cleaned, accent: state.accent, voice_mode: state.voiceMode }),
    });
    if (response.ok) {
      const payload = await response.json();
      if (payload.audio_url) {
        const played = await playAudioUrl(payload.audio_url);
        if (played) {
          return;
        }
      }
    }
  } catch (error) {
    console.error(error);
  }

  if ("speechSynthesis" in window) {
    const utterance = new SpeechSynthesisUtterance(cleaned);
    utterance.rate = 0.92;
    utterance.pitch = 0.82;
    const accentLang = {
      irish: "en-IE",
      scottish: "en-GB",
      scouse: "en-GB",
      jamaican: "en-JM",
      bristolian: "en-GB",
    };
    utterance.lang = accentLang[state.accent] || "en-GB";
    utterance.onstart = () => setState(state.phoneMode ? "phone_active" : "speaking");
    utterance.onend = () => setState(state.phoneMode ? "phone_active" : "idle");
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utterance);
  }
}

if (el.audioPlayer) {
  el.audioPlayer.addEventListener("ended", () => {
    setState(state.phoneMode ? "phone_active" : "idle");
    if (state.sceneAnimation !== "idle" && el.body?.dataset.state !== "reacting") {
      setSceneAnimation("idle");
    }
  });
}

async function readEventStream(response, assistantNode) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let fullText = "";
  let tokensPerSecond = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    const events = buffer.split("\n\n");
    buffer = events.pop() || "";

    for (const event of events) {
      const line = event.split("\n").find((entry) => entry.startsWith("data: "));
      if (!line) {
        continue;
      }
      const payload = JSON.parse(line.slice(6));
      if (payload.type === "delta") {
        fullText += payload.text;
        if (assistantNode) {
          setMessageText(assistantNode, fullText);
          setMessageMeta(assistantNode, "Streaming...");
        }
        updateCaption(fullText, state.phoneMode ? "On the phone" : "Ben is talking");
      } else if (payload.type === "error") {
        throw new Error(payload.detail);
      } else if (payload.type === "meta" && payload.text) {
        fullText = payload.text;
        if (typeof payload.tokens_per_second === "number" && Number.isFinite(payload.tokens_per_second)) {
          tokensPerSecond = payload.tokens_per_second;
        }
      }
    }
  }

  return {
    text: fullText.trim(),
    tokensPerSecond,
  };
}

async function sendUserMessage(text) {
  const content = text.trim();
  if (!content) {
    return;
  }

  appendMessage("user", content);
  if (el.chatInput) {
    el.chatInput.value = "";
  }

  setState("thinking");
  updateCaption("Ben is thinking...", state.phoneMode ? "On the phone" : "Thinking");

  const assistantNode = appendMessage("assistant", "...");
  const endpoint = state.phoneMode ? "/api/phone/stream" : "/api/chat/stream";
  const payload = {
    session_id: sessionId,
    mode: state.phoneMode ? "phone" : "chat",
    accent: state.accent,
    messages: [{ role: "user", content }],
  };

  try {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      throw new Error(await response.text());
    }

    const result = await readEventStream(response, assistantNode);
    const finalText = result.text;
    if (assistantNode) {
      setMessageText(assistantNode, finalText);
      setMessageMeta(
        assistantNode,
        result.tokensPerSecond ? `${result.tokensPerSecond.toFixed(1)} tok/s` : ""
      );
    }
    updateCaption(finalText, state.phoneMode ? "On the phone" : "Idle");
    await speakText(finalText);
  } catch (error) {
    if (assistantNode) {
      setMessageText(assistantNode, "Ben glared at the wiring and refused.");
      setMessageMeta(assistantNode, "");
    }
    appendMessage("system", `Chat failed: ${error.message}`);
    updateCaption("Ben glared at the wiring and refused.", "Error");
    setState("error");
    return;
  }

  setState(state.phoneMode ? "phone_active" : "idle");
}

async function transcribeBlob(blob) {
  const formData = new FormData();
  formData.append("audio", blob, "ben-recording.webm");
  const response = await fetch("/api/transcribe", { method: "POST", body: formData });
  if (!response.ok) {
    throw new Error(await response.text());
  }
  const payload = await response.json();
  return payload.transcript;
}

function setupBrowserSpeechRecognition() {
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Recognition) {
    return;
  }
  state.browserRecognitionAvailable = true;
  const recognition = new Recognition();
  recognition.lang = "en-GB";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;
  recognition.onresult = async (event) => {
    const transcript = event.results[0][0].transcript;
    await sendUserMessage(transcript);
  };
  recognition.onerror = (event) => {
    appendMessage("system", `Browser speech recognition error: ${event.error}`);
    setState(state.phoneMode ? "phone_active" : "idle");
    state.recording = false;
    if (el.micButton) {
      el.micButton.textContent = "Push to talk";
    }
  };
  recognition.onend = () => {
    state.recording = false;
    if (el.micButton) {
      el.micButton.textContent = "Push to talk";
    }
    if (el.body?.dataset.state === "recording") {
      setState(state.phoneMode ? "phone_active" : "idle");
    }
  };
  state.browserRecognition = recognition;
}

async function toggleRecording() {
  if (state.recording) {
    if (state.mediaRecorder) {
      state.mediaRecorder.stop();
      state.mediaRecorder = null;
    }
    if (state.browserRecognition) {
      state.browserRecognition.stop();
    }
    return;
  }

  state.recording = true;
  state.audioChunks = [];
  if (el.micButton) {
    el.micButton.textContent = "Stop listening";
  }
  setState("recording");
  updateCaption("Listening...", state.phoneMode ? "Phone call" : "Listening");

  if (state.sttReady) {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const recorder = new MediaRecorder(stream);
    state.mediaRecorder = recorder;
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        state.audioChunks.push(event.data);
      }
    };
    recorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      state.recording = false;
      if (el.micButton) {
        el.micButton.textContent = "Push to talk";
      }
      setState("thinking");
      try {
        const blob = new Blob(state.audioChunks, { type: "audio/webm" });
        const transcript = await transcribeBlob(blob);
        if (transcript) {
          await sendUserMessage(transcript);
        } else {
          appendMessage("system", "Ben heard static. Try again.");
          setState(state.phoneMode ? "phone_active" : "idle");
        }
      } catch (error) {
        appendMessage("system", `Transcription failed: ${error.message}`);
        setState("error");
      }
    };
    recorder.start();
    return;
  }

  if (state.browserRecognitionAvailable) {
    state.browserRecognition.start();
    return;
  }

  state.recording = false;
  if (el.micButton) {
    el.micButton.textContent = "Push to talk";
  }
  setState("error");
  appendMessage("system", "No speech recognition backend is available.");
}

function installEventHandlers() {
  document.querySelectorAll("[data-action]").forEach((button) => {
    button.addEventListener("click", async () => {
      const action = button.dataset.action;
      if (button.dataset.phoneTrigger === "true" && state.phoneMode) {
        await handleInteraction("phone_hangup");
        return;
      }
      await handleInteraction(action);
    });
  });

  if (el.chatForm && el.chatInput) {
    el.chatForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      await sendUserMessage(el.chatInput.value);
    });

    el.chatInput.addEventListener("keydown", async (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        await sendUserMessage(el.chatInput.value);
      }
    });
  }

  if (el.micButton) {
    el.micButton.addEventListener("click", async () => {
      await toggleRecording();
    });
  }

  if (el.phoneButton) {
    el.phoneButton.addEventListener("click", async () => {
      if (state.phoneMode) {
        await handleInteraction("phone_hangup");
        return;
      }
      updateCaption("The desk phone starts ringing...", "Incoming call");
      setState("reacting");
      if (state.phoneRingUrl) {
        playAudioUrl(state.phoneRingUrl);
      }
      window.setTimeout(() => handleInteraction("phone_answer"), 900);
    });
  }

  if (el.repeatButton) {
    el.repeatButton.addEventListener("click", async () => {
      await handleInteraction("repeat_mode");
    });
  }

  if (el.resetButton) {
    el.resetButton.addEventListener("click", () => {
      if (el.messages) {
        el.messages.innerHTML = "";
      }
      appendMessage("system", "Conversation cleared. Ben pretends not to remember you.");
      updateCaption("Fresh start.", "Idle");
      setPhoneMode(false);
      setState("idle");
    });
  }

  if (el.subtitleToggle) {
    el.subtitleToggle.addEventListener("change", (event) => {
      state.subtitleEnabled = event.target.checked;
    });
  }

  if (el.muteToggle) {
    el.muteToggle.addEventListener("change", (event) => {
      state.muted = event.target.checked;
      if (state.muted) {
        window.speechSynthesis?.cancel();
        el.audioPlayer?.pause();
      }
    });
  }

  if (el.accentSelect) {
    el.accentSelect.addEventListener("change", (event) => {
      state.accent = event.target.value;
      appendMessage("system", `Accent set to ${event.target.options[event.target.selectedIndex].text}.`);
    });
  }

  if (el.voiceModeSelect) {
    el.voiceModeSelect.addEventListener("change", (event) => {
      state.voiceMode = event.target.value;
      appendMessage("system", `Voice set to ${event.target.options[event.target.selectedIndex].text}.`);
    });
  }

  if (el.sceneFrame) {
    el.sceneFrame.addEventListener("pointermove", (event) => {
      const rect = el.sceneFrame.getBoundingClientRect();
      const x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      const y = ((event.clientY - rect.top) / rect.height) * 2 - 1;
      setSceneParallax(x, y);
    });

    el.sceneFrame.addEventListener("pointerleave", () => {
      setSceneParallax(0, 0);
    });
  }
}

async function init() {
  setSceneAnimation("idle");
  setSceneParallax(0, 0);
  setupBrowserSpeechRecognition();
  installEventHandlers();
  appendMessage("system", "Ben is ready. Try the phone, the props, or a question.");
  await fetchStatus();
}

init().catch((error) => {
  console.error(error);
  appendMessage("system", `Startup failed: ${error.message}`);
  updateCaption("Ben tripped over the startup cable.", "Error");
});
