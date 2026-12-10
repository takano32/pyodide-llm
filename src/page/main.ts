import "../styles/chat.css";
import "../styles/picker.css";
import "./dom.ts";
import "./address.ts";
import "./remembered.ts";
import "./opening.ts";
import "./model.ts";
import "./list.ts";
import "./settings.ts";
import "./draw.ts";
import "./isolation.ts";
import "./receiver.ts";
import "./choose.ts";
import "./composer.ts";
import "./first.ts";

import { mountModelPicker } from "./components/ModelPicker.tsx";
import { mountHistoryDrawer } from "./components/HistoryDrawer.tsx";
import { mountOfflineBanner } from "./components/OfflineBanner.tsx";
import { mountStatusIndicator } from "./components/StatusIndicator.tsx";
import { mountStructuredDocUI } from "./structured-doc.ts";
import { select } from "./dom.ts";

mountModelPicker(select);
mountStatusIndicator(document.getElementById("status"));
mountOfflineBanner(document.querySelector("header"));
mountHistoryDrawer(document.querySelector("header"));
mountStructuredDocUI();
