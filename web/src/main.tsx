import { startTransition } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App.tsx";
import "./styles.css";

const rootElement = document.getElementById("root");
if (rootElement) {
  const root = createRoot(rootElement);
  // React splits a transition into short tasks. The first render is one long task otherwise.
  startTransition(() => root.render(<App />));
}
