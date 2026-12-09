// Draws the worked example from example.json (real output of the program for one request).
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const money = (n, cur) => cur + " " + n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const niceDate = (s) => new Date(s + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

  function el(name, attrs, text) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text) e.textContent = text;
    return e;
  }

  function draw(d) {
    const svg = document.getElementById("chart");
    const W = 720, H = 340, L = 64, R = 16, T = 18, B = 40;
    const paid = d.days.map((p) => p.b - d.requested);
    const all = d.days.map((p) => p.b).concat(paid, [d.minimum]);
    const lo = Math.floor((Math.min.apply(null, all) - 60) / 100) * 100;
    const hi = Math.ceil((Math.max.apply(null, all) + 60) / 100) * 100;
    const x = (i) => L + (i * (W - L - R)) / (d.days.length - 1);
    const y = (v) => T + ((hi - v) * (H - T - B)) / (hi - lo);

    for (let v = lo; v <= hi; v += 200) {
      svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "#1f2a22", "stroke-width": 1 }));
      svg.appendChild(el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", fill: "#8a968c", "font-size": 11 }, String(v)));
    }
    [0, Math.floor(d.days.length / 2), d.days.length - 1].forEach((i) => {
      svg.appendChild(el("text", { x: x(i), y: H - 14, "text-anchor": i === 0 ? "start" : i === d.days.length - 1 ? "end" : "middle", fill: "#8a968c", "font-size": 11 }, niceDate(d.days[i].d)));
    });

    svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(d.minimum), y2: y(d.minimum), stroke: "#8a968c", "stroke-dasharray": "5 5", "stroke-width": 1.5 }));
    svg.appendChild(el("text", { x: W - R, y: y(d.minimum) - 6, "text-anchor": "end", fill: "#8a968c", "font-size": 11 }, "minimum " + d.minimum));

    const path = (arr) => arr.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join(" ");
    svg.appendChild(el("path", { d: path(paid), fill: "none", stroke: "#ff6b6b", "stroke-width": 2 }));
    svg.appendChild(el("path", { d: path(d.days.map((p) => p.b)), fill: "none", stroke: "#39d98a", "stroke-width": 2.5 }));

    const wi = d.days.findIndex((p) => p.d === d.weakest.date);
    svg.appendChild(el("circle", { cx: x(wi), cy: y(d.weakest.balance), r: 5.5, fill: "#050505", stroke: "#39d98a", "stroke-width": 2.5 }));
    const anchor = wi > d.days.length * 0.6 ? "end" : "start";
    const dx = anchor === "end" ? -10 : 10;
    svg.appendChild(el("text", { x: x(wi) + dx, y: y(d.weakest.balance) - 12, "text-anchor": anchor, fill: "#39d98a", "font-size": 12, "font-weight": 700 }, "weakest day · " + niceDate(d.weakest.date)));
  }

  function words(d) {
    const margin = d.weakest.balance - d.minimum;
    document.getElementById("story").innerHTML =
      "Someone wants to send <b>" + money(d.requested, d.currency) + "</b>. They have <b>" + money(d.opening, d.currency) +
      "</b> today and want to keep at least <b>" + money(d.minimum, d.currency) + "</b>. Their balance dips to <b>" +
      money(d.weakest.balance, d.currency) + "</b> on " + niceDate(d.weakest.date) + ", so only <b>" + money(margin, d.currency) +
      "</b> is safe to spend today. Paying everything now would break the minimum (red line).";

    const lines = [
      "safe to pay today ........ " + money(d.safe, d.currency),
      "full payment is safe from  " + niceDate(d.earliest),
      "recommended .............. " + d.plan.length + " installments",
    ].concat(d.plan.map((p, i) => "  " + (i + 1) + ". " + niceDate(p.date) + "  " + money(p.amount, d.currency)));
    document.getElementById("answer").textContent = lines.join("\n");
  }

  fetch("example.json")
    .then((r) => r.json())
    .then((d) => { words(d); draw(d); })
    .catch(() => { document.getElementById("story").textContent = "The example could not be loaded."; });
})();
