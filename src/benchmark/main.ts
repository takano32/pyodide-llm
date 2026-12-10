import "../styles/benchmark.css";
import "./dom.ts";
import "./isolation.ts";
import "./running.ts";
import "./section.ts";
import "./cpu.ts";
import "./model.ts";
import "./gpu.ts";
import "./storage.ts";
import "./memory.ts";
import "./report.ts";
import "./run.ts";

import { mountBenchProgress } from "./components/BenchProgress.tsx";
mountBenchProgress(document.getElementById("overall-bar"));
import { mountLocaleToggle } from "../page/i18n.ts";
mountLocaleToggle(document.querySelector("header"));
