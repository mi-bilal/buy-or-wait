(function () {
  'use strict';
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var G = '#00ea64', A = '#ffc83d', R = '#ff5c5c';
  var fmt = function (n, d) { return n.toLocaleString('en-US', { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }); };
  var ease = function (t) { return 1 - Math.pow(1 - t, 4); };

  function tween(from, to, ms, step) {
    if (reduce) { step(to); return; }
    var t0 = performance.now();
    (function f(now) {
      var p = Math.min(1, (now - t0) / ms);
      step(from + (to - from) * ease(p));
      if (p < 1) requestAnimationFrame(f);
    })(t0);
  }

  /* split headings into words */
  document.querySelectorAll('[data-words]').forEach(function (h) {
    var words = h.textContent.trim().split(/\s+/);
    h.setAttribute('aria-label', h.textContent.trim());
    h.innerHTML = words.map(function (w, i) {
      return '<span class="w" aria-hidden="true"><span class="wi" style="transition-delay:' + (i * 70) + 'ms">' + w + '</span></span>';
    }).join(' ');
  });

  /* data */
  Promise.all([
    fetch('data.json').then(function (r) { return r.json(); }),
    fetch('example.json').then(function (r) { return r.json(); })
  ]).then(function (res) {
    buildBars(res[0]);
    buildCats(res[0]);
    buildCards(res[0]);
    buildChart(res[1]);
    watch();
  }).catch(function (e) { if (window.console) console.error('Could not load site data', e); });

  /* decision bars with toggle */
  function buildBars(d) {
    var sets = {
      method: d.method.map(function (r) { return [r[0] === 'Partial payment' ? 'Partial' : r[0], r[1], r[0] === 'Not recommended' ? R : G]; }),
      status: d.status.map(function (r) { return [r[0], r[1], r[0] === 'Not affordable' ? R : (r[0] === 'Affordable with a plan' ? A : G)]; })
    };
    var box = document.getElementById('decbars');
    var max = 81;
    function render(key) {
      box.classList.remove('in');
      box.innerHTML = sets[key].map(function (r, i) {
        return '<div class="bar" style="transition-delay:' + (i * 90) + 'ms"><span>' + r[0] + '</span><div class="t"><i data-w="' + (r[1] / max * 100) + '" style="background:' + r[2] + ';transition-delay:' + (i * 90 + 150) + 'ms"></i></div><b>' + r[1] + '</b></div>';
      }).join('');
      void box.offsetWidth;
      requestAnimationFrame(function () { box.classList.add('in'); fill(box); });
    }
    document.querySelectorAll('.toggle button').forEach(function (b) {
      b.addEventListener('click', function () {
        document.querySelectorAll('.toggle button').forEach(function (x) { x.classList.remove('on'); });
        b.classList.add('on'); render(b.dataset.set);
      });
    });
    box._render = function () { render('method'); };
  }
  function fill(box) {
    box.querySelectorAll('i[data-w]').forEach(function (i) { i.style.width = i.dataset.w + '%'; });
  }

  function buildCats(d) {
    var colour = { Salary: A, Utilities: '#fff', Rent: '#fff' };
    var top = d.categories.slice(0, 6), max = top[0][1];
    document.getElementById('catbars').innerHTML = top.map(function (r, i) {
      return '<div class="bar" style="transition-delay:' + (i * 90) + 'ms"><span>' + r[0] + '</span><div class="t"><i data-w="' + (r[1] / max * 100) + '" style="background:' + (colour[r[0]] || G) + ';transition-delay:' + (i * 90 + 150) + 'ms"></i></div><b>' + fmt(r[1]) + '</b></div>';
    }).join('');
  }

  function buildCards(d) {
    var html = d.scores.map(function (s) {
      return '<div class="card"><div class="n mono" data-to="' + s[1] + '" data-suffix="/25">0/25</div><div class="l">' + s[0].replace('Spending changes needed', 'Spending changes') + '</div><div class="tr"><i data-w="' + (s[1] / 25 * 100) + '"></i></div></div>';
    }).join('');
    html += '<div class="card pass"><div class="n mono" data-to="215" data-suffix="">0</div><div class="l">Tests, all passing</div><div class="tr"><i data-w="100"></i></div></div>';
    document.getElementById('cards').innerHTML = html;
  }

  /* sticky chart */
  var stepApi = function () {};
  function buildChart(ex) {
    var svg = document.getElementById('chart');
    var W = 760, H = 560, pl = 84, pr = 24, pt = 50, pb = 64;
    var bal = ex.days.map(function (d) { return d[1]; });
    var n = bal.length - 1;
    var shifted = bal.map(function (b) { return b - ex.requested; });
    var lo = Math.floor((Math.min.apply(null, shifted.concat([ex.minimum])) - 60) / 100) * 100;
    var hi = Math.ceil((Math.max.apply(null, bal) + 60) / 100) * 100;
    var X = function (i) { return pl + (W - pl - pr) * i / n; };
    var Y = function (v) { return H - pb - (H - pt - pb) * (v - lo) / (hi - lo); };
    var path = function (arr) { return arr.map(function (v, i) { return (i ? 'L' : 'M') + X(i).toFixed(1) + ' ' + Y(v).toFixed(1); }).join(''); };
    var t0 = Date.UTC.apply(null, ex.days[0][0].split('-').map(function (v, i) { return i === 1 ? v - 1 : +v; }));
    var idx = function (s) { var p = s.split('-'); return Math.round((Date.UTC(+p[0], p[1] - 1, +p[2]) - t0) / 864e5); };
    var mon = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    var lab = function (i) { var d = new Date(t0 + i * 864e5); return d.getUTCDate() + ' ' + mon[d.getUTCMonth()]; };
    var s = '';
    for (var v = Math.ceil(lo / 500) * 500; v <= hi; v += 500) {
      s += '<line x1="' + pl + '" x2="' + (W - pr) + '" y1="' + Y(v) + '" y2="' + Y(v) + '" stroke="#262626" stroke-width="2"/><text x="' + (pl - 12) + '" y="' + (Y(v) + 7) + '" font-size="20" text-anchor="end">' + fmt(v) + '</text>';
    }
    [0, 30, 60, 90].forEach(function (i) { s += '<text x="' + X(i) + '" y="' + (H - 22) + '" font-size="20" text-anchor="' + (i === 0 ? 'start' : i === 90 ? 'end' : 'middle') + '">' + lab(i) + '</text>'; });
    var wi = idx(ex.weakest.date), ei = idx(ex.earliest);
    // minimum
    s += '<g class="fx" data-from="2"><line x1="' + pl + '" x2="' + (W - pr) + '" y1="' + Y(ex.minimum) + '" y2="' + Y(ex.minimum) + '" stroke="' + A + '" stroke-width="4" stroke-dasharray="14 10"/><text x="' + (W - pr) + '" y="' + (Y(ex.minimum) + 30) + '" font-size="22" text-anchor="end" style="fill:' + A + '">Minimum ' + fmt(ex.minimum) + '</text></g>';
    // paid in full
    s += '<path class="draw" data-from="4" data-to="4" pathLength="1" d="' + path(shifted) + '" fill="none" stroke="' + R + '" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>';
    s += '<text class="fx" data-from="4" data-to="4" x="' + (W - pr) + '" y="' + (H - pb - 14) + '" font-size="22" text-anchor="end" style="fill:' + R + '">Pay all today: breaks the minimum</text>';
    // balance
    s += '<path class="draw" data-from="1" pathLength="1" d="' + path(bal) + '" fill="none" stroke="' + G + '" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>';
    // weakest day bracket
    s += '<g class="fx" data-from="3" data-to="3"><line x1="' + X(wi) + '" x2="' + X(wi) + '" y1="' + Y(ex.minimum) + '" y2="' + Y(ex.weakest.balance) + '" stroke="#fff" stroke-width="4"/><circle cx="' + X(wi) + '" cy="' + Y(ex.weakest.balance) + '" r="11" fill="#0a0a0a" stroke="#fff" stroke-width="5"/><text x="' + (X(wi) + 22) + '" y="' + (Y((ex.minimum + ex.weakest.balance) / 2) + 8) + '" font-size="24">' + fmt(ex.safe, 2) + ' room</text></g>';
    // plan
    s += '<g class="fx" data-from="5">';
    ex.plan.forEach(function (p) { var i = idx(p.date); s += '<line x1="' + X(i) + '" x2="' + X(i) + '" y1="' + (pt) + '" y2="' + (H - pb) + '" stroke="' + A + '" stroke-width="4"/><circle cx="' + X(i) + '" cy="' + Y(bal[i]) + '" r="10" fill="' + A + '"/><text x="' + X(i) + '" y="' + (pt - 14) + '" font-size="20" text-anchor="middle" style="fill:' + A + '">' + p.amount + '</text>'; });
    s += '<line x1="' + X(ei) + '" x2="' + X(ei) + '" y1="' + pt + '" y2="' + (H - pb) + '" stroke="' + G + '" stroke-width="4" stroke-dasharray="3 9"/><text x="' + X(ei) + '" y="' + (H - pb - 14) + '" font-size="20" text-anchor="middle" style="fill:' + G + '">full</text></g>';
    svg.innerHTML = s;

    var rl = document.getElementById('rl'), rv = document.getElementById('rv');
    var cur = 0, last = null;
    var vals = [
      null,
      ['Opening balance', ex.opening, G],
      ['Minimum to keep', ex.minimum, A],
      ['Room on the weakest day', ex.safe, '#fff'],
      ['Safe to pay today', ex.safe, G],
      ['Payment plan', null, A]
    ];
    stepApi = function (k) {
      if (k === cur) return; cur = k;
      svg.querySelectorAll('[data-from]').forEach(function (el) {
        var f = +el.dataset.from, t = el.dataset.to ? +el.dataset.to : 99;
        el.classList.toggle('show', k >= f && k <= t);
      });
      var v = vals[k]; rl.textContent = v[0]; rv.style.color = v[2];
      if (v[1] == null) { rv.textContent = '3 × ' + fmt(ex.plan[0].amount, 2); last = null; }
      else { var from = last == null ? 0 : last; tween(from, v[1], 900, function (x) { rv.textContent = 'EUR ' + fmt(x, 2); }); last = v[1]; }
    };
    stepApi(1);
  }

  /* observers */
  function watch() {
    var steps = document.querySelectorAll('.step');
    var so = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting) {
          steps.forEach(function (s) { s.classList.remove('on'); });
          e.target.classList.add('on'); stepApi(+e.target.dataset.step);
        }
      });
    }, { rootMargin: '-45% 0px -45% 0px' });
    steps.forEach(function (s) { so.observe(s); });

    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (!e.isIntersecting) return;
        var el = e.target; io.unobserve(el);
        el.classList.add('in');
        if (el.classList.contains('bars')) fill(el);
        if (el.id === 'decbars') el._render();
        if (el.classList.contains('cards')) countCards(el);
        if (el.classList.contains('count')) { var to = +el.dataset.count; tween(0, to, 1800, function (x) { el.textContent = fmt(Math.round(x)); }); }
        if (el.id === 'flowgrid') el.querySelectorAll('.st').forEach(function (c, i) { setTimeout(function () { c.classList.add('in'); }, reduce ? 0 : i * 130); });
        if (el.classList.contains('row')) { /* staggered via delay below */ }
      });
    }, { threshold: .25 });
    document.querySelectorAll('[data-reveal],[data-words],.bars,.cards,.row,.count,#flowgrid,.big').forEach(function (el, i) {
      if (el.classList.contains('row')) el.style.transitionDelay = '0ms';
      io.observe(el);
    });
  }
  function countCards(el) {
    el.querySelectorAll('.n').forEach(function (n, i) {
      var to = +n.dataset.to, suf = n.dataset.suffix;
      setTimeout(function () { tween(0, to, 1500, function (x) { n.textContent = Math.round(x) + suf; }); }, i * 120);
    });
    el.querySelectorAll('.tr i').forEach(function (b) { b.style.width = b.dataset.w + '%'; });
  }
})();
