import "../styles/chat.css";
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

import { mountStatusIndicator } from "./components/StatusIndicator.tsx";
mountStatusIndicator(document.getElementById("status"));
