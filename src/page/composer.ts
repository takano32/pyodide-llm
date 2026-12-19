// src/page/composer.ts (T355): the text field and the round button: what is sent to the worker, and the stop.
import { filled } from "../models/filled.ts";
import { $, $el, files, fit, prompt, run, select } from "./dom.ts";
import { fromTemplate, longest, model, takesPrompts } from "./model.ts";
import { answer, answerBegan, generating, idle } from "./answer.ts";
import { reasoningEffort, settings } from "./settings.ts";
import { message, showRun } from "./draw.ts";
import { opensThought } from "./thought.ts";
import { translationAsked } from "./target.ts";
import { mediaAsked } from "./image.ts";
import { clearAttachedAudio, getAttachedAudio } from "./audio.ts";
import { loadingAwake, worker } from "./receiver.ts";
import { errorMessage } from "../runtime/failure.ts";
import { historyStore } from "./history.ts";
import { postSubmitKeyboardAction, resetPromptAfterSubmit, shouldIgnoreRapidStopTap, shouldSubmitOnPromptKeydown } from "./mobile-ui.ts";

// Enter breaks the line and Shift + Enter does too; Ctrl + Enter or Cmd + Enter sends. A phone has neither key
// and sends with the button.
let imeComposing = false;
let submittedViaKeyboard = false;
prompt.addEventListener("compositionstart", () => {
  imeComposing = true;
});
prompt.addEventListener("compositionend", () => {
  imeComposing = false;
});
prompt.onkeydown = (event) => {
  if (shouldSubmitOnPromptKeydown(event, imeComposing)) {
    event.preventDefault();
    submittedViaKeyboard = true;
    $el("composer", HTMLFormElement).requestSubmit();
  }
};
prompt.oninput = fit;
if (/Mac|iPhone|iPad/.test(navigator.platform)) {
  $("send-hint").textContent = "⌘ ⏎";
  run.title = "⌘ + Enter";
}

let lastRunStartMs = 0;

run.onclick = (event) => {
  // While generating the button stops the run instead of submitting the form. A textarea never submits a form
  // implicitly, so nothing but a press of the button itself arrives here.
  if (generating) {
    event.preventDefault();
    if (shouldIgnoreRapidStopTap(Date.now(), lastRunStartMs)) return;
    loadingAwake.release("generate");
    worker.postMessage({ type: "stop" });
  }
};

$("composer").onsubmit = async (event) => {
  event.preventDefault();
  // Ctrl + Enter asks for this even while the button is disabled or a run is going on
  if (run.disabled || generating || !takesPrompts()) {
    return;
  }
  lastRunStartMs = Date.now();
  select.disabled = files.disabled = true;
  message("user", prompt.value);
  void historyStore.appendMessage("user", prompt.value, model.id);
  // an instruction-tuned model gets what was typed inside the form it was trained on; the bubble shows what was typed
  // what src/models.ts says for this model, or what its own chat_template gave (T73). T669: a model that translates
  // with PLaMo 3 Translate's request has none: the engine puts the request together of what was typed, in the language
  // of the field above (target.ts), and the translation is drawn as plain text
  const translate = model.pfml ? translationAsked() : undefined;
  const template = translate ? undefined : model.template ?? fromTemplate;
  const effort = reasoningEffort();
  let sent = template ? filled(template, prompt.value) : prompt.value;
  if (effort) {
    sent = sent.replaceAll("{reasoning_effort}", effort);
    if (effort === "off" && opensThought(sent) && sent.endsWith("<think>\n")) sent += "</think>\n\n";
  }
  // T556: the answer of such a model is drawn as Markdown, but for its thinking, where the format leaves it in a thought
  // (<think>, or harmony's analysis channel: T592.1)
  const drawn = { markdown: Boolean(template), thinking: Boolean(template) && opensThought(sent) };
  const how = answerBegan(message("model"), settings, longest, () => crypto.getRandomValues(new Uint32Array(1))[0], drawn);
  if (!how) return;  // (T468.3: one is being written: the guard above keeps from here)
  showRun();
  const abortSend = () => {
    loadingAwake.release("generate");
    answer?.remove();
    idle();
    showRun();
    run.disabled = !takesPrompts();
    select.disabled = files.disabled = false;
  };
  let media: Awaited<ReturnType<typeof mediaAsked>>;
  try {
    media = await mediaAsked(model);
  } catch (error) {
    abortSend();
    message("model error", errorMessage(error));
    return;
  }
  if (!takesPrompts()) {
    abortSend();
    return;
  }
  const audio = getAttachedAudio();
  if (audio) clearAttachedAudio();
  loadingAwake.acquire("generate");
  worker.postMessage({
    type: "generate",
    prompt: sent,
    echo: !template && !translate,
    ...how,
    ...(translate && { translate }),
    ...(media.image && { image: media.image }),
    ...(media.video && { video: media.video }),
    ...(audio && { audio }),
  });
  const coarsePointer = typeof window !== "undefined" && typeof window.matchMedia === "function" ? window.matchMedia("(pointer: coarse)").matches : false;
  const viewportHeight = window.visualViewport?.height ?? window.innerHeight;
  const kbAction = postSubmitKeyboardAction({ coarsePointer, viewportHeight, submittedViaKeyboard });
  submittedViaKeyboard = false;
  resetPromptAfterSubmit(prompt, kbAction, fit);
};
