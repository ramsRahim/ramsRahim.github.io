/* Simulink-style neural-net block diagram drawn behind the page.
   Runs only while the "neural" theme is active; static if the visitor
   prefers reduced motion; pauses when the tab is hidden. */
(function () {
    'use strict';
    var canvas = document.querySelector('.neural-canvas');
    if (!canvas || !canvas.getContext) return;

    var root = document.documentElement;
    var ctx = canvas.getContext('2d');
    var layer = document.createElement('canvas');   // cached static diagram
    var lctx = layer.getContext('2d');
    var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    var ACCENT = '#5eead4', YELLOW = '#facc15';
    var FG = function (a) { return 'rgba(213,230,236,' + a + ')'; };
    var AC = function (a) { return 'rgba(94,234,212,' + a + ')'; };
    var MONO = '"Geist Mono", ui-monospace, SFMono-Regular, Menlo, monospace';

    /* ---------- diagram, in a 1600 x 1000 design space ---------- */
    var blocks = [
        // left column: conv stack into an MLP subsystem
        { t: 'port',  x: 60,   y: 100, w: 76,  h: 34,  label: 'x(t)' },
        { t: 'gain',  x: 180,  y: 92,  w: 56,  h: 50,  label: 'K' },
        { t: 'sum',   x: 288,  y: 95,  w: 44,  h: 44 },
        { t: 'block', x: 180,  y: 210, w: 150, h: 50,  label: 'Conv2d 3×3' },
        { t: 'block', x: 180,  y: 300, w: 150, h: 50,  label: 'BatchNorm' },
        { t: 'act',   x: 180,  y: 390, w: 150, h: 50,  label: 'ReLU', glyph: 'relu' },
        { t: 'mlp',   x: 75,   y: 490, w: 315, h: 250, label: 'MLP subsystem', layers: [4, 6, 6, 3] },
        { t: 'block', x: 180,  y: 790, w: 150, h: 50,  label: 'Softmax' },
        // right column: attention + recurrent loop into a scope
        { t: 'block', x: 1305, y: 100, w: 170, h: 80,  label: 'Multi-Head Attn', ports: ['Q', 'K', 'V'] },
        { t: 'block', x: 1315, y: 225, w: 150, h: 50,  label: 'LayerNorm' },
        { t: 'block', x: 1250, y: 320, w: 90,  h: 50,  label: '1/s' },
        { t: 'block', x: 1440, y: 320, w: 90,  h: 50,  label: '1/z' },
        { t: 'sum',   x: 1368, y: 410, w: 44,  h: 44 },
        { t: 'block', x: 1315, y: 500, w: 150, h: 50,  label: 'W·x + b' },
        { t: 'act',   x: 1315, y: 590, w: 150, h: 50,  label: 'tanh', glyph: 'tanh' },
        { t: 'scope', x: 1315, y: 690, w: 150, h: 105, label: 'Scope' }
    ];

    var wires = [
        [[136, 117], [180, 117]],
        [[236, 117], [288, 117]],
        [[332, 117], [400, 117], [400, 180], [255, 180], [255, 210]],
        [[255, 260], [255, 300]],
        [[255, 350], [255, 390]],
        [[255, 440], [255, 490]],
        [[255, 465], [130, 465], [130, 165], [310, 165], [310, 139]],      // residual
        [[255, 740], [255, 790]],
        [[255, 840], [255, 950], [1270, 950], [1270, 742], [1315, 742]],   // to scope, along the bottom
        [[160, 117], [160, 45], [1270, 45], [1270, 125], [1305, 125]],     // to Q, along the top
        [[1270, 125], [1270, 145], [1305, 145]],                           // K
        [[1270, 145], [1270, 165], [1305, 165]],                           // V
        [[1390, 180], [1390, 225]],
        [[1390, 275], [1390, 295], [1295, 295], [1295, 320]],
        [[1295, 370], [1295, 432], [1368, 432]],
        [[1485, 370], [1485, 432], [1412, 432]],
        [[1390, 454], [1390, 500]],
        [[1390, 550], [1390, 590]],
        [[1390, 640], [1390, 690]],
        [[1390, 665], [1560, 665], [1560, 295], [1485, 295], [1485, 320]]  // recurrent feedback
    ];
    var branchDots = [[160, 117], [255, 465], [1270, 125], [1270, 145], [1390, 665]];

    wires = wires.map(function (pts, i) {
        var segs = [], len = 0;
        for (var k = 1; k < pts.length; k++) {
            var dx = pts[k][0] - pts[k - 1][0], dy = pts[k][1] - pts[k - 1][1];
            var l = Math.sqrt(dx * dx + dy * dy);
            segs.push({ a: pts[k - 1], dx: dx, dy: dy, l: l });
            len += l;
        }
        return { pts: pts, segs: segs, len: len, phase: (i * 137) % 400, n: len > 700 ? 3 : 1 };
    });

    function pointAt(w, d) {
        for (var i = 0; i < w.segs.length; i++) {
            var s = w.segs[i];
            if (d <= s.l) return [s.a[0] + s.dx * d / s.l, s.a[1] + s.dy * d / s.l];
            d -= s.l;
        }
        return w.pts[w.pts.length - 1];
    }

    /* ---------- geometry ---------- */
    var W = 0, H = 0, dpr = 1, s = 1, ox = 0, oy = 0;

    function resize() {
        W = window.innerWidth; H = window.innerHeight;
        dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = layer.width = Math.round(W * dpr);
        canvas.height = layer.height = Math.round(H * dpr);
        if (W < 820) {               // phones: show the left column only
            s = W / 470; ox = -20 * s; oy = 40;
        } else {                     // fit the width so both side columns stay on screen
            s = W / 1600;
            ox = 0; oy = (H - 1000 * s) / 2;
        }
        drawStatic();
    }

    function useDesignSpace(c) { c.setTransform(s * dpr, 0, 0, s * dpr, ox * dpr, oy * dpr); }

    function rr(c, x, y, w, h, r) {
        c.beginPath();
        c.moveTo(x + r, y);
        c.arcTo(x + w, y, x + w, y + h, r);
        c.arcTo(x + w, y + h, x, y + h, r);
        c.arcTo(x, y + h, x, y, r);
        c.arcTo(x, y, x + w, y, r);
        c.closePath();
    }

    function text(c, str, x, y, size, color, align) {
        c.font = size + 'px ' + MONO;
        c.fillStyle = color;
        c.textAlign = align || 'center';
        c.textBaseline = 'middle';
        c.fillText(str, x, y);
    }

    function mlpNodes(b) {
        var rows = b.layers, out = [];
        for (var l = 0; l < rows.length; l++) {
            var y = b.y + 55 + l * ((b.h - 85) / (rows.length - 1));
            var row = [];
            for (var j = 0; j < rows[l]; j++) row.push([b.x + 40 + (j + 0.5) * ((b.w - 80) / rows[l]), y]);
            out.push(row);
        }
        return out;
    }

    function scopeScreen(b) { return { x: b.x + 10, y: b.y + 26, w: b.w - 20, h: b.h - 36 }; }

    /* ---------- static layer ---------- */
    function drawStatic() {
        var c = lctx;
        c.setTransform(1, 0, 0, 1, 0, 0);
        c.clearRect(0, 0, layer.width, layer.height);
        useDesignSpace(c);
        c.lineJoin = 'miter';

        // wires + arrowheads
        wires.forEach(function (w) {
            c.strokeStyle = FG(0.26); c.lineWidth = 1.6;
            c.beginPath();
            c.moveTo(w.pts[0][0], w.pts[0][1]);
            for (var k = 1; k < w.pts.length; k++) c.lineTo(w.pts[k][0], w.pts[k][1]);
            c.stroke();
            var a = w.pts[w.pts.length - 2], e = w.pts[w.pts.length - 1];
            var ang = Math.atan2(e[1] - a[1], e[0] - a[0]);
            c.save(); c.translate(e[0], e[1]); c.rotate(ang);
            c.fillStyle = FG(0.5);
            c.beginPath(); c.moveTo(0, 0); c.lineTo(-9, -4.5); c.lineTo(-9, 4.5); c.closePath(); c.fill();
            c.restore();
        });
        branchDots.forEach(function (p) {
            c.fillStyle = FG(0.55); c.beginPath(); c.arc(p[0], p[1], 3.5, 0, Math.PI * 2); c.fill();
        });

        blocks.forEach(function (b) {
            var cx = b.x + b.w / 2, cy = b.y + b.h / 2;
            c.lineWidth = 1.4;
            if (b.t === 'port') {
                rr(c, b.x, b.y, b.w, b.h, b.h / 2);
                c.fillStyle = 'rgba(8,16,22,0.92)'; c.fill();
                c.strokeStyle = FG(0.45); c.stroke();
                text(c, b.label, cx, cy, 14, FG(0.85));
            } else if (b.t === 'gain') {
                c.beginPath(); c.moveTo(b.x, b.y); c.lineTo(b.x + b.w, cy); c.lineTo(b.x, b.y + b.h); c.closePath();
                c.fillStyle = 'rgba(8,16,22,0.92)'; c.fill();
                c.strokeStyle = AC(0.55); c.stroke();
                text(c, b.label, b.x + b.w * 0.36, cy, 15, FG(0.85));
            } else if (b.t === 'sum') {
                c.beginPath(); c.arc(cx, cy, b.w / 2, 0, Math.PI * 2);
                c.fillStyle = 'rgba(8,16,22,0.92)'; c.fill();
                c.strokeStyle = AC(0.55); c.stroke();
                text(c, 'Σ', cx, cy + 1, 19, FG(0.85));
                text(c, '+', b.x - 6, cy - 12, 11, FG(0.5));
                text(c, '+', cx + 12, b.y + b.h + 8, 11, FG(0.5));
            } else if (b.t === 'mlp') {
                c.setLineDash([6, 5]);
                rr(c, b.x, b.y, b.w, b.h, 10);
                c.fillStyle = 'rgba(8,16,22,0.55)'; c.fill();
                c.strokeStyle = AC(0.35); c.stroke();
                c.setLineDash([]);
                text(c, b.label, b.x + 14, b.y + 18, 12, FG(0.55), 'left');
                var rows = mlpNodes(b);
                c.strokeStyle = FG(0.09); c.lineWidth = 0.8;
                for (var l = 0; l + 1 < rows.length; l++) {
                    rows[l].forEach(function (p) {
                        rows[l + 1].forEach(function (q) {
                            c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); c.stroke();
                        });
                    });
                }
            } else {
                rr(c, b.x, b.y, b.w, b.h, 6);
                c.fillStyle = 'rgba(8,16,22,0.92)'; c.fill();
                c.strokeStyle = AC(0.55); c.stroke();
                if (b.t === 'scope') {
                    text(c, b.label, b.x + 10, b.y + 13, 11, FG(0.6), 'left');
                    var sc = scopeScreen(b);
                    c.fillStyle = '#020608'; c.fillRect(sc.x, sc.y, sc.w, sc.h);
                    c.strokeStyle = FG(0.08); c.lineWidth = 0.6;
                    for (var gx = 1; gx < 5; gx++) { c.beginPath(); c.moveTo(sc.x + sc.w * gx / 5, sc.y); c.lineTo(sc.x + sc.w * gx / 5, sc.y + sc.h); c.stroke(); }
                    for (var gy = 1; gy < 4; gy++) { c.beginPath(); c.moveTo(sc.x, sc.y + sc.h * gy / 4); c.lineTo(sc.x + sc.w, sc.y + sc.h * gy / 4); c.stroke(); }
                } else if (b.t === 'act') {
                    text(c, b.label, b.x + (b.w - 40) / 2, cy, 14, FG(0.85));
                    c.strokeStyle = AC(0.8); c.lineWidth = 1.6;
                    var gx0 = b.x + b.w - 44, gy0 = b.y + 12, gw = 30, gh = b.h - 24;
                    c.beginPath();
                    if (b.glyph === 'relu') {
                        c.moveTo(gx0, gy0 + gh); c.lineTo(gx0 + gw / 2, gy0 + gh); c.lineTo(gx0 + gw, gy0);
                    } else {
                        for (var i = 0; i <= 20; i++) {
                            var u = i / 20, v = Math.tanh((u - 0.5) * 6);
                            c[i ? 'lineTo' : 'moveTo'](gx0 + u * gw, gy0 + gh / 2 - v * gh / 2);
                        }
                    }
                    c.stroke();
                } else {
                    text(c, b.label, cx, cy, 14, FG(0.85));
                    if (b.ports) b.ports.forEach(function (p, i) {
                        text(c, p, b.x + 9, b.y + 25 + i * 20, 10, FG(0.5), 'left');
                    });
                }
            }
        });
    }

    /* ---------- per-frame ---------- */
    function draw(t) {
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(layer, 0, 0);
        useDesignSpace(ctx);

        // signal pulses along the wires
        ctx.shadowColor = ACCENT;
        wires.forEach(function (w) {
            for (var k = 0; k < w.n; k++) {
                var d = (t * 150 + w.phase + k * w.len / w.n) % w.len;
                for (var tail = 3; tail >= 0; tail--) {
                    var dd = d - tail * 7;
                    if (dd < 0) continue;
                    var p = pointAt(w, dd);
                    ctx.shadowBlur = tail ? 0 : 10 * dpr;
                    ctx.fillStyle = AC(tail ? 0.5 - tail * 0.12 : 1);
                    ctx.beginPath(); ctx.arc(p[0], p[1], tail ? 2.4 : 3.3, 0, Math.PI * 2); ctx.fill();
                }
            }
        });

        // MLP activations ripple layer by layer
        blocks.forEach(function (b) {
            if (b.t === 'mlp') {
                mlpNodes(b).forEach(function (row, l) {
                    row.forEach(function (p, j) {
                        var a = 0.5 + 0.5 * Math.sin(t * 1.8 - l * 1.1 + j * 0.9 + l * j * 0.3);
                        ctx.shadowBlur = 14 * a * dpr;
                        ctx.fillStyle = AC(0.18 + 0.8 * a);
                        ctx.beginPath(); ctx.arc(p[0], p[1], 6.5, 0, Math.PI * 2); ctx.fill();
                        ctx.shadowBlur = 0;
                        ctx.strokeStyle = FG(0.4); ctx.lineWidth = 1;
                        ctx.stroke();
                    });
                });
            } else if (b.t === 'scope') {
                var sc = scopeScreen(b), mid = sc.y + sc.h / 2;
                ctx.shadowBlur = 6 * dpr;
                [[YELLOW, function (u) { return 0.7 * Math.sin(Math.PI * 2 * u * 1.5 - t * 2.2) + 0.25 * Math.sin(Math.PI * 2 * u * 4.3 - t * 3.7); }],
                 [ACCENT, function (u) { return 0.8 * Math.tanh(3 * Math.sin(Math.PI * 2 * u - t * 1.3)); }]
                ].forEach(function (tr) {
                    ctx.shadowColor = tr[0]; ctx.strokeStyle = tr[0]; ctx.lineWidth = 1.5;
                    ctx.beginPath();
                    for (var i = 0; i <= 60; i++) {
                        var u = i / 60;
                        ctx[i ? 'lineTo' : 'moveTo'](sc.x + u * sc.w, mid - tr[1](u) * sc.h * 0.38);
                    }
                    ctx.stroke();
                });
                ctx.shadowColor = ACCENT;
            }
        });
        ctx.shadowBlur = 0;
    }

    /* ---------- lifecycle ---------- */
    var running = false, raf = 0;

    function frame(now) {
        if (!running) return;
        draw(now / 1000);
        raf = requestAnimationFrame(frame);
    }

    function start() {
        if (running) return;
        resize();
        if (reduce) { draw(2); return; }
        running = true;
        raf = requestAnimationFrame(frame);
    }

    function stop() {
        running = false;
        cancelAnimationFrame(raf);
    }

    function active() { return root.getAttribute('data-theme') === 'neural'; }
    function sync() { if (active() && !document.hidden) start(); else stop(); }

    new MutationObserver(sync).observe(root, { attributes: true, attributeFilter: ['data-theme'] });
    document.addEventListener('visibilitychange', sync);

    var pending = false;
    window.addEventListener('resize', function () {
        if (!active() || pending) return;
        pending = true;
        requestAnimationFrame(function () { pending = false; resize(); if (reduce) draw(2); });
    });

    if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(function () { if (active()) { drawStatic(); if (reduce) draw(2); } });
    }

    sync();
})();
