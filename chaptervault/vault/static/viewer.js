/* ChapterVault secure reader.
 *
 * Pages arrive as watermarked images rendered on the server; the manuscript file itself never
 * reaches the browser. This script draws them onto canvases, keeps only the pages near the
 * viewport in memory, and hides the content whenever the window loses focus or access ends.
 */
(function () {
  'use strict';

  var cfg = JSON.parse(document.getElementById('viewer-config').textContent);
  var stage = document.getElementById('stage');
  var pagesEl = document.getElementById('pages');
  var curtain = document.getElementById('curtain');
  var pageInput = document.getElementById('page-input');
  var zoomLabel = document.getElementById('zoom-label');
  var toast = document.getElementById('toast');
  var notesPanel = document.getElementById('notes');
  var notesToggle = document.getElementById('notes-toggle');
  var noteList = document.getElementById('note-list');
  var noteForm = document.getElementById('note-form');
  var notePage = document.getElementById('note-page');
  var notesCount = document.getElementById('notes-count');

  var BASE_WIDTH = 880;
  var MAX_ACTIVE = 3;
  var GONE = [401, 403, 404];  // signed out, access withdrawn, or chapter replaced/deleted
  var zoom = 1;
  var current = 1;
  var ended = false;
  var active = 0;
  var notes = [];
  var widest = Math.max.apply(null, cfg.pages.map(function (p) { return p[0]; }));

  var leaves = cfg.pages.map(function (size, index) {
    var el = document.createElement('div');
    el.className = 'leaf';
    el.setAttribute('data-n', String(index + 1));
    var canvas = document.createElement('canvas');
    canvas.width = 0;
    canvas.height = 0;
    el.appendChild(canvas);
    var marks = document.createElement('div');
    marks.className = 'marks';
    el.appendChild(marks);
    pagesEl.appendChild(el);
    return { n: index + 1, w: size[0], h: size[1], el: el, canvas: canvas, marks: marks, near: false, loading: false, have: 0 };
  });

  // ------------------------------------------------------------- layout
  function layout() {
    var fit = Math.min(BASE_WIDTH, stage.clientWidth - 32);
    leaves.forEach(function (leaf) {
      var width = Math.max(160, Math.round(fit * zoom * (leaf.w / widest)));
      leaf.el.style.width = width + 'px';
      leaf.el.style.height = Math.round(width * leaf.h / leaf.w) + 'px';
    });
    zoomLabel.textContent = Math.round(zoom * 100) + '%';
  }

  function setZoom(next) {
    next = Math.max(0.5, Math.min(2.5, next));
    if (next === zoom) return;
    var anchor = leaves[current - 1];
    var offset = (stage.scrollTop - anchor.el.offsetTop) / anchor.el.offsetHeight;
    zoom = next;
    layout();
    stage.scrollTop = anchor.el.offsetTop + offset * anchor.el.offsetHeight;
    pump();
  }

  // ------------------------------------------------------------ loading
  function wantedWidth(leaf) {
    var ratio = Math.min(window.devicePixelRatio || 1, 2);
    var width = Math.round(leaf.el.clientWidth * ratio / 200) * 200;
    return Math.max(400, Math.min(2200, width));
  }

  function unload(leaf) {
    leaf.canvas.width = 0;
    leaf.canvas.height = 0;
    leaf.have = 0;
    leaf.el.classList.remove('loaded');
  }

  function pump() {
    if (ended) return;
    for (var i = 0; i < leaves.length && active < MAX_ACTIVE; i++) {
      var leaf = leaves[i];
      if (leaf.near && !leaf.loading && leaf.have < wantedWidth(leaf) && !(leaf.retryAt > Date.now())) {
        load(leaf);
      }
    }
  }

  // A page that fails to arrive is asked for again after a pause that doubles each time (2, 4, 8,
  // 16, then every 30 seconds), never straight away: an immediate retry of a page that keeps
  // failing would send requests as fast as the connection allows.
  function load(leaf) {
    var want = wantedWidth(leaf);
    var failed = false;
    var why = '';
    leaf.loading = true;
    active++;
    fetch(cfg.pageUrl + leaf.n + '?w=' + want, { credentials: 'same-origin', cache: 'no-store' })
      .then(function (response) {
        if (response.status === 429) {
          return new Promise(function (resolve) { setTimeout(resolve, 5000); });
        }
        if (!response.ok) {
          failed = true;
          why = 'the server answered ' + response.status;
          return response.json().catch(function () { return {}; }).then(function (info) {
            if (GONE.indexOf(response.status) !== -1) {
              endAccess(info.message || 'Your access to this chapter has ended.');
            }
          });
        }
        return response.blob().then(createImageBitmap).then(function (bitmap) {
          if (leaf.near && !ended) {
            leaf.canvas.width = bitmap.width;
            leaf.canvas.height = bitmap.height;
            leaf.canvas.getContext('2d').drawImage(bitmap, 0, 0);
            leaf.have = want;
            leaf.el.classList.add('loaded');
            fetchOutlines(leaf);
          }
          bitmap.close();
        });
      })
      .catch(function (error) {                // offline, interrupted, or an image that would not decode
        failed = true;
        why = String((error && (error.message || error.name)) || 'no connection');
      })
      .then(function () {
        leaf.loading = false;
        active--;
        if (failed && !ended) {
          leaf.fails = (leaf.fails || 0) + 1;
          var pause = Math.min(30000, 1000 * Math.pow(2, leaf.fails));
          leaf.retryAt = Date.now() + pause;
          if (leaf.fails > 1) leaf.el.classList.add('failed');
          // Told to the author once per page, with the reason, so a reviewer who cannot see a
          // page is not mistaken for one who is pulling pages too fast.
          if (leaf.fails === 3) report('display_failed', why, leaf.n);
          setTimeout(pump, pause + 50);
        } else {
          leaf.fails = 0;
          leaf.retryAt = 0;
          leaf.el.classList.remove('failed');
        }
        pump();
      });
  }

  var observer = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
      var leaf = leaves[Number(entry.target.getAttribute('data-n')) - 1];
      leaf.near = entry.isIntersecting;
      if (!leaf.near) unload(leaf);
    });
    pump();
  }, { root: stage, rootMargin: '900px 0px' });

  // ------------------------------------------------------- page tracking
  function findCurrent() {
    var line = stage.scrollTop + stage.clientHeight * 0.35;
    var low = 0, high = leaves.length - 1;
    while (low < high) {
      var mid = (low + high + 1) >> 1;
      if (leaves[mid].el.offsetTop <= line) low = mid; else high = mid - 1;
    }
    return low + 1;
  }

  var ticking = false;
  stage.addEventListener('scroll', function () {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      ticking = false;
      var page = findCurrent();
      if (page !== current) {
        current = page;
        if (document.activeElement !== pageInput) pageInput.value = String(page);
        refreshTarget();
        markNotes();
      }
    });
  });

  function goTo(page) {
    page = Math.max(1, Math.min(leaves.length, page | 0));
    stage.scrollTop = leaves[page - 1].el.offsetTop - 10;
  }

  pageInput.addEventListener('change', function () { goTo(Number(pageInput.value)); stage.focus(); });
  pageInput.addEventListener('keydown', function (event) { if (event.key === 'Enter') { pageInput.blur(); } });
  document.getElementById('zoom-in').addEventListener('click', function () { setZoom(zoom + 0.25); });
  document.getElementById('zoom-out').addEventListener('click', function () { setZoom(zoom - 0.25); });
  window.addEventListener('resize', function () { layout(); pump(); });

  // ---------------------------------------------------------- protection
  function post(url, body) {
    return fetch(url, {
      method: 'POST', credentials: 'same-origin', cache: 'no-store',
      headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': cfg.csrf },
      body: JSON.stringify(body || {})
    });
  }

  function report(kind, detail, page) {
    post(cfg.eventUrl, { kind: kind, detail: detail || '', page: page || current }).catch(function () {});
  }

  function say(message) {
    toast.textContent = message;
    toast.hidden = false;
    clearTimeout(say.timer);
    say.timer = setTimeout(function () { toast.hidden = true; }, 3500);
  }

  function hide() { curtain.hidden = false; }
  function reveal() { if (!ended && !document.hidden) curtain.hidden = true; }

  function endAccess(message) {
    if (ended) return;
    ended = true;
    leaves.forEach(unload);
    observer.disconnect();
    document.getElementById('curtain-title').textContent = 'This chapter is closed';
    document.getElementById('curtain-text').textContent = message;
    document.getElementById('curtain-exit').hidden = false;
    curtain.hidden = false;
  }

  function editable(target) {
    return target && target.closest && target.closest('textarea, input');
  }

  // How often the reader window is left, and for how long, is counted for the author (not in the
  // author's own preview). Only the counts leave the browser, with the next heartbeat.
  var away = { n: 0, brief: 0 };
  var leftAt = 0;

  function left() {
    hide();
    if (!leftAt && !ended && !cfg.isAuthor) leftAt = Date.now();
  }

  function back() {
    reveal();
    if (!leftAt || document.hidden || !document.hasFocus()) return;
    var seconds = (Date.now() - leftAt) / 1000;
    leftAt = 0;
    if (seconds < 1) return;                   // a flicker of focus, not a departure
    away.n++;
    if (seconds < cfg.briefAbsence) away.brief++;
  }

  window.addEventListener('blur', left);
  window.addEventListener('focus', back);
  document.addEventListener('visibilitychange', function () { if (document.hidden) left(); else back(); });
  curtain.addEventListener('click', function () { window.focus(); reveal(); });

  document.addEventListener('contextmenu', function (event) { if (!editable(event.target)) event.preventDefault(); });
  document.addEventListener('dragstart', function (event) { event.preventDefault(); });
  document.addEventListener('selectstart', function (event) { if (!editable(event.target)) event.preventDefault(); });
  document.addEventListener('copy', function (event) {
    if (!editable(event.target)) { event.preventDefault(); report('copy_attempt', 'copy'); }
  });

  // Some systems tell the browser when the key goes down, some only when it comes up, some both:
  // one press is recorded once.
  var lastCapture = 0;

  function captureKey(name) {
    hide();
    setTimeout(reveal, 2500);
    if (Date.now() - lastCapture < 1500) return;
    lastCapture = Date.now();
    report('capture_key', name);
  }

  document.addEventListener('keydown', function (event) {
    var key = (event.key || '').toLowerCase();
    var mod = event.ctrlKey || event.metaKey;
    if (mod && key === 'p') {
      event.preventDefault();
      report('print_attempt', 'keyboard shortcut');
      say('Printing is disabled for this review copy.');
    } else if (mod && key === 's') {
      event.preventDefault();
      report('copy_attempt', 'save shortcut');
      say('Saving is disabled for this review copy.');
    } else if (key === 'printscreen' || (event.metaKey && event.shiftKey && (key === '3' || key === '4' || key === '5' || key === 's'))) {
      captureKey(event.key);
    } else if (!editable(event.target) && !mod) {
      if (key === '+' || key === '=') setZoom(zoom + 0.25);
      else if (key === '-') setZoom(zoom - 0.25);
    }
  });
  document.addEventListener('keyup', function (event) {
    if ((event.key || '').toLowerCase() === 'printscreen') captureKey('PrintScreen');
  });
  window.addEventListener('beforeprint', function () { hide(); report('print_attempt', 'print dialog'); });
  window.addEventListener('afterprint', reveal);

  // Heartbeat: records reading time and closes the reader within seconds if access is withdrawn.
  setInterval(function () {
    if (ended || document.hidden) return;
    var sent = { n: away.n, brief: away.brief };
    post(cfg.pingUrl, { page: current, away: sent }).then(function (response) {
      if (GONE.indexOf(response.status) !== -1) {
        response.json().catch(function () { return {}; }).then(function (info) {
          endAccess(info.message || 'Your access to this chapter has ended.');
        });
      } else {
        if (response.ok) { away.n -= sent.n; away.brief -= sent.brief; }
        pump();
      }
    }).catch(function () {});
  }, 20000);

  // ---------------------------------------------------------- reading coverage
  // A paragraph counts as read when the text on screen has been visible, with the window in
  // focus, for at least as long as a very fast reader would need for it. Each second on screen is
  // shared among the visible paragraphs by length, so a full screen of text takes as long as its
  // word count says. A paragraph scrolled past too quickly keeps a marker in the margin, and the
  // chapter can only be marked as reviewed when no marker is left. A page with no paragraphs
  // (a figure, a scan) counts once it has been on screen for a few seconds.
  var cover = cfg.coverage || null;            // absent in the author's preview
  var READ_SECONDS = 5;
  var paras = {};                              // page number -> its paragraphs and their state
  var onScreen = {};
  var countedAsRead = {};
  var covButton = document.getElementById('cov-button');

  function setUpCoverage(leaf, data) {
    var boxes = data.blocks || [], words = data.words || [], done = data.covered || {};
    var entry = { boxes: boxes, words: words, required: [], done: {}, credit: {}, seen: {}, bars: {} };
    words.forEach(function (count, index) {
      if (count < cover.minWords) return;      // page numbers, running heads and the like
      entry.required.push(index);
      if (done[String(index)]) { entry.done[index] = true; return; }
      var box = boxes[index];
      var bar = document.createElement('button');
      bar.type = 'button';
      bar.className = 'cov';
      bar.style.top = (box[1] * 100) + '%';
      bar.style.height = ((box[3] - box[1]) * 100) + '%';
      bar.style.left = Math.max(0, box[0] * 100 - 2.6) + '%';
      bar.title = 'Not read yet. Click to mark this paragraph as reviewed.';
      bar.setAttribute('aria-label', 'A paragraph on page ' + leaf.n + ' is not read yet. Mark it as reviewed');
      bar.addEventListener('click', function (event) {
        event.stopPropagation();
        sendCoverage(leaf.n, [index], 'confirmed');
      });
      leaf.marks.appendChild(bar);
      entry.bars[index] = bar;
    });
    paras[leaf.n] = entry;
  }

  function showCoverage() {
    if (!cover || !covButton) return;
    covButton.hidden = false;
    covButton.classList.toggle('solid', cover.left === 0 && !cover.reviewed);
    covButton.classList.toggle('done', cover.reviewed);
    if (cover.reviewed) {
      covButton.textContent = 'Reviewed \u2713';
      covButton.title = 'You marked this chapter as reviewed. Click to remove the mark.';
    } else if (cover.left === 0) {
      covButton.textContent = 'Mark as reviewed';
      covButton.title = 'Everything in this chapter has been read. Tell the author you have finished it.';
    } else {
      covButton.textContent = cover.left + ' to read';
      covButton.title = 'Paragraphs you have not read yet. Click to go to the next one.';
    }
  }

  function accessEnded(response) {
    if (GONE.indexOf(response.status) === -1) return false;
    response.json().catch(function () { return {}; }).then(function (info) {
      endAccess(info.message || 'Your access to this chapter has ended.');
    });
    return true;
  }

  function sendCoverage(page, indexes, how) {
    var entry = paras[page];
    indexes = indexes.filter(function (index) { return !entry.done[index]; });
    if (!indexes.length) return;
    indexes.forEach(function (index) {          // hide the marker at once; the server confirms below
      entry.done[index] = true;
      if (entry.bars[index]) entry.bars[index].classList.add('sent');
    });
    post(cfg.coverUrl, { page: page, paras: indexes, how: how }).then(function (response) {
      if (accessEnded(response)) return null;
      if (!response.ok) throw new Error('not recorded');
      return response.json().then(function (data) {
        indexes.forEach(function (index) {
          if (entry.bars[index]) { entry.bars[index].remove(); delete entry.bars[index]; }
        });
        var finishedNow = cover.left > 0 && data.left === 0;
        cover.left = data.left;
        cover.pagesLeft[page - 1] = data.pageLeft;
        showCoverage();
        if (finishedNow) say('Everything read. You can now mark this chapter as reviewed.');
      });
    }).catch(function () {                      // offline or a server hiccup: count it again later
      indexes.forEach(function (index) {
        entry.done[index] = false;
        entry.credit[index] = 0;
        if (entry.bars[index]) entry.bars[index].classList.remove('sent');
      });
    });
  }

  function sendPagesRead(pages) {
    post(cfg.readUrl, { pages: pages }).then(function (response) {
      if (accessEnded(response)) return;
      if (!response.ok) throw new Error('not recorded');
      pages.forEach(function (n) {
        if (cover.pagesLeft[n - 1] > 0) { cover.pagesLeft[n - 1] = 0; cover.left = Math.max(0, cover.left - 1); }
      });
      showCoverage();
    }).catch(function () {
      pages.forEach(function (n) { countedAsRead[n] = false; onScreen[n] = READ_SECONDS - 1; });
    });
  }

  function trackReading() {
    if (ended || document.hidden || !curtain.hidden) return;
    var frame = stage.getBoundingClientRect();
    var rate = cover.wordsPerMinute / 60;       // words a second
    var visible = [], words = 0, pages = [];
    leaves.forEach(function (leaf) {
      var entry = paras[leaf.n];
      if (!entry || !leaf.have) return;
      var rect = leaf.el.getBoundingClientRect();
      if (!entry.required.length) {             // no paragraphs here: the few-seconds rule for the page
        var shown = Math.min(rect.bottom, frame.bottom) - Math.max(rect.top, frame.top);
        if (countedAsRead[leaf.n] || (shown < 0.5 * rect.height && shown < 0.5 * frame.height)) return;
        onScreen[leaf.n] = (onScreen[leaf.n] || 0) + 1;
        if (onScreen[leaf.n] >= READ_SECONDS) { countedAsRead[leaf.n] = true; pages.push(leaf.n); }
        return;
      }
      entry.required.forEach(function (index) {
        if (entry.done[index]) return;
        var box = entry.boxes[index];
        var top = rect.top + box[1] * rect.height, bottom = rect.top + box[3] * rect.height;
        var part = Math.min(bottom, frame.bottom) - Math.max(top, frame.top);
        if (part >= 0.6 * (bottom - top) || part >= 0.5 * frame.height) {
          visible.push([leaf.n, entry, index]);
          words += entry.words[index];
          entry.seen[index] = true;
        } else if (entry.seen[index] && entry.bars[index] && !entry.bars[index].classList.contains('missed')) {
          entry.bars[index].classList.add('missed');   // it was on screen and left before it could be read
          entry.bars[index].title = 'Skipped. Scroll back to read it, or click to mark it as reviewed.';
        }
      });
    });
    var finished = {};
    visible.forEach(function (item) {
      var entry = item[1], index = item[2];
      entry.credit[index] = (entry.credit[index] || 0) + entry.words[index] / words;   // this second, shared by length
      // (a hair of tolerance, so paragraphs sharing a screen finish on the same tick despite rounding)
      if (entry.credit[index] >= entry.words[index] / rate - 1e-6) (finished[item[0]] = finished[item[0]] || []).push(index);
    });
    Object.keys(finished).forEach(function (page) { sendCoverage(Number(page), finished[page], 'seen'); });
    if (pages.length) sendPagesRead(pages);
  }

  // "N to read" takes the reviewer to the next paragraph they have not read, wherever it is.
  function jumpToUnread(n, tries) {
    var leaf = leaves[n - 1], entry = paras[n];
    var index = entry ? entry.required.filter(function (i) { return !entry.done[i]; })[0] : undefined;
    if (entry && index !== undefined) {
      stage.scrollTop = leaf.el.offsetTop + entry.boxes[index][1] * leaf.el.offsetHeight - stage.clientHeight * 0.25;
      flash(entry.bars[index]);
      return;
    }
    goTo(n);                                    // not loaded yet (or a page without text): go there and look again
    if (!entry && tries < 25) setTimeout(function () { jumpToUnread(n, tries + 1); }, 300);
  }

  if (cover) {
    showCoverage();
    setInterval(trackReading, 1000);
    covButton.addEventListener('click', function () {
      if (cover.reviewed) {
        if (!window.confirm('Remove the "reviewed" mark from this chapter?')) return;
        post(cfg.reviewedUrl, { done: false }).then(function (response) {
          if (response.ok) { cover.reviewed = false; showCoverage(); }
        });
      } else if (cover.left === 0) {
        post(cfg.reviewedUrl, { done: true }).then(function (response) {
          return response.json().then(function (data) {
            if (response.ok) {
              cover.reviewed = true;
              say('Marked as reviewed. Thank you.');
            } else {
              if (typeof data.left === 'number') cover.left = data.left;
              say(data.message || 'Not everything has been read yet.');
            }
            showCoverage();
          });
        }).catch(function () { say('That could not be saved. Check your connection.'); });
      } else {
        for (var step = 0; step < leaves.length; step++) {
          var n = ((current - 1 + step) % leaves.length) + 1;
          if (cover.pagesLeft[n - 1] > 0) { jumpToUnread(n, 0); return; }
        }
      }
    });
  }

  // ------------------------------------------------- pinning notes to passages
  // The server sends paragraph outlines: rectangles only, never text. Clicking one, or dragging
  // a box anywhere on a page, selects the passage the next note will be pinned to.
  var outlines = {};       // page number -> list of [left, top, right, bottom] as fractions of the page
  var selection = null;    // { page, box }
  var drag = null;
  var afterDrag = false;
  var hoverMark = makeMark('hover');
  var pickMark = makeMark('pick');
  var noteScope = document.getElementById('note-scope');
  var noteClear = document.getElementById('note-clear');

  function makeMark(kind) {
    var el = document.createElement('div');
    el.className = 'mark ' + kind;
    return el;
  }

  function place(el, box) {
    el.style.left = (box[0] * 100) + '%';
    el.style.top = (box[1] * 100) + '%';
    el.style.width = ((box[2] - box[0]) * 100) + '%';
    el.style.height = ((box[3] - box[1]) * 100) + '%';
  }

  function fetchOutlines(leaf) {
    if ((!cfg.canComment && !cover) || outlines[leaf.n]) return;
    outlines[leaf.n] = [];
    fetch(cfg.blocksUrl + leaf.n, { credentials: 'same-origin', cache: 'no-store' })
      .then(function (response) { return response.ok ? response.json() : { blocks: [] }; })
      .then(function (data) {
        outlines[leaf.n] = data.blocks || [];
        if (cover && !paras[leaf.n]) setUpCoverage(leaf, data);
      })
      .catch(function () { delete outlines[leaf.n]; });
  }

  function leafOf(target) {
    var el = target && target.closest ? target.closest('.leaf') : null;
    return el ? leaves[Number(el.getAttribute('data-n')) - 1] : null;
  }

  function pointOn(leaf, event) {
    var rect = leaf.el.getBoundingClientRect();
    return [Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
            Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height))];
  }

  function outlineAt(leaf, point) {
    var best = null;
    (outlines[leaf.n] || []).forEach(function (box) {
      if (point[0] >= box[0] && point[0] <= box[2] && point[1] >= box[1] && point[1] <= box[3]) {
        if (!best || (box[2] - box[0]) * (box[3] - box[1]) < (best[2] - best[0]) * (best[3] - best[1])) best = box;
      }
    });
    return best;
  }

  function refreshTarget() {
    if (!notePage) return;
    notePage.textContent = String(selection ? selection.page : current);
    noteScope.textContent = selection ? '· selected passage' : '· whole page';
    noteClear.hidden = !selection;
  }

  function select(leaf, box) {
    selection = { page: leaf.n, box: box };
    place(pickMark, box);
    leaf.marks.appendChild(pickMark);
    hoverMark.remove();
    refreshTarget();
    if (notesPanel.hidden) toggleNotes(true);
    document.getElementById('note-body').focus({ preventScroll: true });
  }

  function clearSelection() {
    selection = null;
    pickMark.remove();
    refreshTarget();
  }

  if (cfg.canComment) {
    document.body.classList.add('can-mark');
    pagesEl.addEventListener('pointermove', function (event) {
      if (ended) return;
      if (drag) {
        var now = pointOn(drag.leaf, event);
        if (!drag.moved && Math.abs(event.clientX - drag.x) + Math.abs(event.clientY - drag.y) > 8) drag.moved = true;
        if (drag.moved) {
          drag.box = [Math.min(drag.start[0], now[0]), Math.min(drag.start[1], now[1]),
                      Math.max(drag.start[0], now[0]), Math.max(drag.start[1], now[1])];
          place(pickMark, drag.box);
          drag.leaf.marks.appendChild(pickMark);
          hoverMark.remove();
        }
        return;
      }
      var leaf = leafOf(event.target);
      var box = leaf && event.pointerType !== 'touch' ? outlineAt(leaf, pointOn(leaf, event)) : null;
      if (box && !event.target.closest('.mark.pinned')) {
        place(hoverMark, box);
        leaf.marks.appendChild(hoverMark);
      } else {
        hoverMark.remove();
      }
    });
    pagesEl.addEventListener('pointerleave', function () { hoverMark.remove(); });
    pagesEl.addEventListener('pointerdown', function (event) {
      var leaf = leafOf(event.target);
      // Dragging a box is for mouse and pen; on touch screens a drag scrolls, and a tap selects a paragraph.
      if (!leaf || ended || event.button !== 0 || event.pointerType === 'touch' || event.target.closest('.mark.pinned, .cov')) return;
      drag = { leaf: leaf, start: pointOn(leaf, event), x: event.clientX, y: event.clientY, moved: false, box: null };
    });
    window.addEventListener('pointerup', function () {
      if (!drag) return;
      var done = drag;
      drag = null;
      if (!done.moved) return;  // a plain click, handled by the click listener
      afterDrag = true;
      setTimeout(function () { afterDrag = false; }, 0);
      if (done.box && done.box[2] - done.box[0] > 0.02 && done.box[3] - done.box[1] > 0.008) {
        select(done.leaf, done.box);
      } else if (selection) {
        place(pickMark, selection.box);
        leaves[selection.page - 1].marks.appendChild(pickMark);
      } else {
        pickMark.remove();
      }
    });
    pagesEl.addEventListener('click', function (event) {
      if (afterDrag || ended || event.target.closest('.mark.pinned, .cov')) return;
      var leaf = leafOf(event.target);
      if (!leaf) return;
      var box = outlineAt(leaf, pointOn(leaf, event));
      if (box) select(leaf, box);
      else if (selection) clearSelection();
    });
    noteClear.addEventListener('click', clearSelection);
  }

  function flash(el) {
    if (!el) return;
    el.classList.remove('flash');
    void el.offsetWidth;  // restart the animation
    el.classList.add('flash');
  }

  function drawNoteMarks() {
    leaves.forEach(function (leaf) {
      Array.prototype.slice.call(leaf.marks.querySelectorAll('.mark.pinned')).forEach(function (el) { el.remove(); });
    });
    notes.forEach(function (note) {
      var leaf = leaves[note.page - 1];
      if (!note.box || !leaf) return;
      var el = makeMark('pinned');
      el.setAttribute('data-id', String(note.id));
      var kinds = (note.categories || []).map(function (category) { return category.name; }).join(', ');
      el.title = (cfg.isAuthor ? note.author + ': ' : '') + [kinds, note.body].filter(Boolean).join(' \u2014 ');
      if (note.categories && note.categories.length) el.classList.add('cat', 'c-' + note.categories[0].color);
      place(el, note.box);
      el.addEventListener('click', function (event) { event.stopPropagation(); showNote(note.id); });
      leaf.marks.insertBefore(el, leaf.marks.firstChild);
    });
  }

  // From a highlight on the page to its note in the panel ...
  function showNote(id) {
    if (notesPanel.hidden) toggleNotes(true);
    var item = noteList.querySelector('.note[data-id="' + id + '"]');
    if (item) {
      item.scrollIntoView({ block: 'nearest' });
      flash(item);
    }
  }

  // ... and from a note in the panel to its place on the page.
  function showMark(note) {
    var leaf = leaves[note.page - 1];
    if (!leaf) return;
    if (!note.box) { goTo(note.page); return; }
    stage.scrollTop = leaf.el.offsetTop + note.box[1] * leaf.el.offsetHeight - stage.clientHeight * 0.3;
    flash(leaf.marks.querySelector('.mark.pinned[data-id="' + note.id + '"]'));
  }

  // The author's "Show on page" buttons open the reader at #p=<page>&n=<note>.
  function openFromHash() {
    var match = /p=(\d+)(?:&n=(\d+))?/.exec(window.location.hash);
    if (!match) return;
    var wanted = match[2] ? notes.filter(function (note) { return note.id === Number(match[2]); })[0] : null;
    if (wanted) {
      toggleNotes(true);
      showMark(wanted);
      showNote(wanted.id);
    } else {
      goTo(Number(match[1]));
    }
  }

  // ----------------------------------------------------------- categories
  // The author defines the kinds of note. A reviewer taps any that apply; the line under the
  // buttons explains whichever one is pointed at, focused or was picked last, so the meaning is
  // visible on touch screens too, where there is no hover.
  var categories = cfg.categories || [];

  function makePicker(selectedIds, alreadyOnNote) {
    var options = categories.slice();
    (alreadyOnNote || []).forEach(function (category) {   // a retired category stays on a note that has it
      if (!options.some(function (other) { return other.id === category.id; })) options.push(category);
    });
    var chosen = (selectedIds || []).filter(function (id) {
      return options.some(function (other) { return other.id === id; });
    });
    var wrap = document.createElement('div');
    wrap.className = 'catpick';
    var picker = { el: wrap, get: function () { return chosen.slice(); }, reset: function () {} };
    if (!options.length) { wrap.hidden = true; return picker; }

    var caption = document.createElement('div');
    caption.className = 'cat-caption';
    caption.textContent = 'Kind of note (optional, pick any that apply)';
    var row = document.createElement('div');
    row.className = 'chips';
    row.setAttribute('role', 'group');
    row.setAttribute('aria-label', 'Kind of note');
    var help = document.createElement('p');
    help.className = 'cat-help';
    help.setAttribute('aria-live', 'polite');

    function describe(category) { return category.name + ': ' + (category.description || 'No explanation given.'); }
    function resting() {
      if (!chosen.length) return 'Point at or tap a category to see what it means.';
      var last = chosen[chosen.length - 1];
      return describe(options.filter(function (other) { return other.id === last; })[0]);
    }
    function explain(category) { help.textContent = category ? describe(category) : resting(); }

    var buttons = options.map(function (category) {
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'chip c-' + category.color;
      button.textContent = category.name;
      button.setAttribute('aria-pressed', String(chosen.indexOf(category.id) !== -1));
      button.addEventListener('click', function () {
        var at = chosen.indexOf(category.id);
        if (at === -1) chosen.push(category.id); else chosen.splice(at, 1);
        button.setAttribute('aria-pressed', String(at === -1));
        explain(at === -1 ? category : null);
      });
      button.addEventListener('mouseenter', function () { explain(category); });
      button.addEventListener('focus', function () { explain(category); });
      button.addEventListener('mouseleave', function () { explain(null); });
      button.addEventListener('blur', function () { explain(null); });
      row.appendChild(button);
      return button;
    });
    picker.reset = function () {
      chosen = [];
      buttons.forEach(function (button) { button.setAttribute('aria-pressed', 'false'); });
      explain(null);
    };
    explain(null);
    wrap.appendChild(caption);
    wrap.appendChild(row);
    wrap.appendChild(help);
    return picker;
  }

  function categoryLabels(list) {
    var tags = document.createElement('div');
    tags.className = 'note-tags';
    list.forEach(function (category) {
      var tag = document.createElement('span');
      tag.className = 'cat-label c-' + category.color;
      tag.textContent = category.name;
      tag.title = category.description || '';
      tags.appendChild(tag);
    });
    return tags;
  }

  var notePicker = null;
  if (noteForm) {
    notePicker = makePicker([]);
    document.getElementById('note-cats').appendChild(notePicker.el);
    if (categories.length) {
      document.getElementById('note-body').placeholder = 'Add details (optional if you picked a category)\u2026';
    }
  }

  // ---------------------------------------------------------------- notes
  function markNotes() {
    Array.prototype.forEach.call(noteList.children, function (node) {
      node.classList.toggle('here', Number(node.getAttribute('data-page')) === current);
    });
  }

  function renderNotes() {
    noteList.textContent = '';
    notesCount.hidden = notes.length === 0;
    notesCount.textContent = String(notes.length);
    if (!notes.length) {
      var empty = document.createElement('p');
      empty.className = 'notes-empty';
      empty.textContent = cfg.isAuthor ? 'No reviewer has left feedback on this chapter yet.'
        : 'No notes yet. Notes are private between you and the author.';
      noteList.appendChild(empty);
      drawNoteMarks();
      return;
    }
    var order = function (a, b) {
      return a.page - b.page || (a.box ? a.box[1] : -1) - (b.box ? b.box[1] : -1) || a.id - b.id;
    };
    notes.slice().sort(order).forEach(function (note) {
      var item = document.createElement('div');
      item.className = 'note';
      item.setAttribute('data-page', String(note.page));
      item.setAttribute('data-id', String(note.id));
      var meta = document.createElement('div');
      meta.className = 'note-meta';
      var jump = document.createElement('button');
      jump.type = 'button';
      jump.textContent = 'Page ' + note.page + (note.box ? ' · passage' : '') + (cfg.isAuthor ? ' · ' + note.author : '');
      jump.addEventListener('click', function () { showMark(note); });
      meta.appendChild(jump);
      var body = document.createElement('div');
      body.className = 'note-body';
      body.textContent = note.body;
      body.hidden = !note.body;
      if (note.mine && cfg.canComment) {
        var actions = document.createElement('span');
        actions.className = 'note-actions';
        var edit = document.createElement('button');
        edit.type = 'button';
        edit.textContent = 'Edit';
        edit.addEventListener('click', function () { editNote(note, item, body); });
        var del = document.createElement('button');
        del.type = 'button';
        del.className = 'del';
        del.textContent = 'Delete';
        del.addEventListener('click', function () {
          if (!window.confirm('Delete this note?')) return;
          post(cfg.commentsUrl + '/' + note.id + '/delete').then(function (response) {
            if (response.ok) {
              notes = notes.filter(function (other) { return other.id !== note.id; });
              renderNotes();
            }
          });
        });
        actions.appendChild(edit);
        actions.appendChild(del);
        meta.appendChild(actions);
      }
      item.appendChild(meta);
      if (note.categories && note.categories.length) item.appendChild(categoryLabels(note.categories));
      if (note.quote) {
        var quote = document.createElement('div');
        quote.className = 'note-quote';
        quote.textContent = '\u201c' + (note.quote.length > 260 ? note.quote.slice(0, 260) + '\u2026' : note.quote) + '\u201d';
        item.appendChild(quote);
      }
      item.appendChild(body);
      if (note.edited) {
        var edited = document.createElement('div');
        edited.className = 'note-edited';
        edited.textContent = 'Edited';
        item.appendChild(edited);
      }
      noteList.appendChild(item);
    });
    markNotes();
    drawNoteMarks();
  }

  // Swap a note's text for an editing box, in place. The passage it is pinned to does not move.
  function editNote(note, item, body) {
    if (item.querySelector('.note-edit')) return;
    var form = document.createElement('form');
    form.className = 'note-edit';
    var picker = makePicker((note.categories || []).map(function (category) { return category.id; }), note.categories);
    var field = document.createElement('textarea');
    field.maxLength = 5000;
    field.rows = Math.min(10, Math.max(3, Math.ceil(note.body.length / 38)));
    field.value = note.body;
    field.setAttribute('aria-label', 'Edit note on page ' + note.page);
    var save = document.createElement('button');
    save.className = 'vbtn solid';
    save.textContent = 'Save';
    var cancel = document.createElement('button');
    cancel.type = 'button';
    cancel.className = 'vbtn';
    cancel.textContent = 'Cancel';
    cancel.addEventListener('click', renderNotes);
    field.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') { event.stopPropagation(); renderNotes(); }
    });
    form.addEventListener('submit', function (event) {
      event.preventDefault();
      var text = field.value.trim();
      var kinds = picker.get();
      if (!text && !kinds.length) { say('A note needs a category or some text. Delete it if you no longer want it.'); return; }
      save.disabled = true;
      post(cfg.commentsUrl + '/' + note.id + '/edit', { body: text, categories: kinds }).then(function (response) {
        return response.json().then(function (data) {
          if (response.ok) {
            notes = notes.map(function (other) { return other.id === note.id ? data : other; });
            renderNotes();
          } else if (response.status === 403 && data.error && data.error !== 'Forbidden') {
            endAccess(data.message);
          } else {
            save.disabled = false;
            say(data.message || 'The note could not be saved.');
          }
        });
      }).catch(function () { save.disabled = false; say('The note could not be saved. Check your connection.'); });
    });
    form.appendChild(picker.el);
    form.appendChild(field);
    form.appendChild(save);
    form.appendChild(cancel);
    var shown = item.querySelector('.note-tags');   // the editor shows the categories itself
    if (shown) shown.remove();
    item.replaceChild(form, body);
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  }

  function toggleNotes(open) {
    notesPanel.hidden = !open;
    notesToggle.setAttribute('aria-expanded', String(open));
    layout();
    pump();
  }
  notesToggle.addEventListener('click', function () { toggleNotes(notesPanel.hidden); });
  document.getElementById('notes-close').addEventListener('click', function () { toggleNotes(false); });

  if (noteForm) {
    noteForm.addEventListener('submit', function (event) {
      event.preventDefault();
      var field = document.getElementById('note-body');
      var text = field.value.trim();
      var kinds = notePicker.get();
      if (!text && !kinds.length) {
        say(categories.length ? 'Pick a category or write a note.' : 'Write a note first.');
        return;
      }
      var note = selection ? { page: selection.page, body: text, box: selection.box } : { page: current, body: text };
      note.categories = kinds;
      post(cfg.commentsUrl, note).then(function (response) {
        return response.json().then(function (data) {
          if (response.ok) {
            notes.push(data);
            field.value = '';
            notePicker.reset();
            clearSelection();
            renderNotes();
          } else if (response.status === 403 && data.error) {
            endAccess(data.message);
          } else {
            say(data.message || 'The note could not be saved.');
          }
        });
      }).catch(function () { say('The note could not be saved. Check your connection.'); });
    });
  }

  fetch(cfg.commentsUrl, { credentials: 'same-origin', cache: 'no-store' })
    .then(function (response) { return response.ok ? response.json() : []; })
    .then(function (list) { notes = list; renderNotes(); openFromHash(); })
    .catch(function () {});

  // ----------------------------------------------------------------- start
  // A browser that is being driven by a program says so in a few standard places. When it does,
  // nothing is loaded and the author is told. This catches test software and the agents built on
  // it; an assistant working inside an ordinary browser leaves no such mark and is not caught.
  function automationMarks() {
    var marks = [];
    try {
      if (navigator.webdriver) marks.push('webdriver');
      if (/HeadlessChrome|PhantomJS/i.test(navigator.userAgent)) marks.push('headless browser');
      if (window.callPhantom || window._phantom || window.__nightmare) marks.push('scripted browser');
      if (window.domAutomation || window.domAutomationController) marks.push('automation controller');
      if (Object.keys(document).some(function (key) { return /^\$?cdc_/.test(key); })) marks.push('chromedriver');
    } catch (error) { /* a browser that will not answer is treated as an ordinary one */ }
    return marks;
  }

  layout();
  var marks = cfg.isAuthor ? [] : automationMarks();
  if (marks.length) {
    report('automation', marks.join(', '));
    endAccess('Chapters can only be opened by a person using an ordinary web browser. Automated tools ' +
      'and AI agents are not allowed, and this attempt has been recorded for the author.');
    return;
  }
  leaves.forEach(function (leaf) { observer.observe(leaf.el); });
  stage.focus();
})();
