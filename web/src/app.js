const $ = (id) => document.getElementById(id);
const worker = new Worker("./worker.js", { type: "module" });
const times = [];
let turn = 0;
let ready = false;

function show(list, items) {
  list.replaceChildren(...items.map(({ id, title, brand }) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = title;
    li.append(name);
    if (brand) li.append(Object.assign(document.createElement("small"), { textContent: brand }));
    if (ready) {
      const more = Object.assign(document.createElement("button"), { type: "button", textContent: "Similar items" });
      more.setAttribute("aria-label", `Similar items to ${title}`);
      more.onclick = () => worker.postMessage({ type: "similar", id });
      li.append(more);
    }
    return li;
  }));
  if (!items.length) list.append(Object.assign(document.createElement("li"), { textContent: "Nothing found", className: "empty" }));
}

function search(query) {
  if (!query.trim()) return;
  $("query").value = query;
  history.replaceState(null, "", `?q=${encodeURIComponent(query.trim())}`); // so the link can be shared
  $("results").hidden = false;
  $("similar").hidden = true;
  $("trained").classList.toggle("waiting", true);
  if (!ready) $("time").textContent = "The model is still loading. Keyword results show first.";
  worker.postMessage({ type: "search", query: query.trim(), turn: ++turn });
}

worker.onmessage = ({ data }) => {
  if (data.type === "progress") $("bar").value = data.share;
  if (data.type === "keywords-ready") {
    $("count").textContent = data.count.toLocaleString("en-CA");
    if ($("query").value.trim()) search($("query").value);
  }
  if (data.type === "ready") {
    ready = true;
    $("loading").hidden = true;
    $("status").textContent = "Ready. Everything now runs on your device.";
    if ($("query").value.trim()) search($("query").value);
  }
  if (data.type === "error") {
    $("loading").hidden = true;
    $("status").textContent = `Something went wrong: ${data.message}`;
  }
  if (data.type === "keyword-results" && data.turn === turn) show($("keyword"), data.items);
  if (data.type === "results" && data.turn === turn) {
    show($("trained"), data.items);
    $("trained").classList.remove("waiting");
    times.push(data.ms);
    const middle = [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];
    const seconds = (ms) => `${(ms / 1000).toFixed(1)} seconds`;
    $("time").textContent = `Found and ranked in ${seconds(data.ms)} on your device.` +
      (times.length > 2 ? ` Your middle time over ${times.length} searches is ${seconds(middle)}.` : "");
  }
  if (data.type === "similar") {
    $("similar").hidden = false;
    $("similar-to").textContent = data.of.title;
    show($("similar-list"), data.items);
    $("similar").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
};
worker.onerror = () => { $("status").textContent = "This browser could not start the search. A current Chrome, Edge, Firefox or Safari works."; };

$("form").addEventListener("submit", (e) => { e.preventDefault(); search($("query").value); });
document.querySelectorAll("[data-query]").forEach((b) => b.addEventListener("click", () => search(b.dataset.query)));

const asked = new URLSearchParams(location.search).get("q");
if (asked) search(asked.slice(0, 200));
