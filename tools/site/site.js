// The list of sections below the video: click to jump, the current one is marked.
(function () {
  var video = document.querySelector('.video video');
  if (!video) return;
  var links = Array.prototype.slice.call(document.querySelectorAll('.video li a'));
  links.forEach(function (a) {
    a.addEventListener('click', function (event) {
      event.preventDefault();
      video.currentTime = Number(a.dataset.time);
      video.play();
      video.scrollIntoView({ block: 'nearest' });
    });
  });
  video.addEventListener('timeupdate', function () {
    var now = links.filter(function (a) { return Number(a.dataset.time) <= video.currentTime + 0.05; }).pop();
    links.forEach(function (a) {
      if (a === now) a.setAttribute('aria-current', 'true');
      else a.removeAttribute('aria-current');
    });
  });
})();

// Shows one source file at a time. Without JavaScript all files are simply listed.
(function () {
  var tabs = document.querySelectorAll('.tabs a');
  var files = document.querySelectorAll('.file');
  if (!tabs.length) return;

  function show(name) {
    files.forEach(function (f) { f.hidden = f.dataset.file !== name; });
    tabs.forEach(function (t) {
      if (t.dataset.file === name) t.setAttribute('aria-current', 'true');
      else t.removeAttribute('aria-current');
    });
  }

  function fromAddress() {
    var name = decodeURIComponent(location.hash).replace('#code-', '');
    var file = Array.prototype.find.call(files, function (f) { return f.dataset.file === name; });
    if (!file) return false;
    show(name);
    file.scrollIntoView();
    return true;
  }

  tabs.forEach(function (t) {
    t.addEventListener('click', function (event) {
      event.preventDefault();  // switch without jumping
      show(t.dataset.file);
      history.replaceState(null, '', t.getAttribute('href'));
    });
  });
  // Links to a file in the text.
  document.querySelectorAll('article a[href^="#code-"]').forEach(function (a) {
    a.addEventListener('click', function () { setTimeout(fromAddress, 0); });
  });
  window.addEventListener('hashchange', fromAddress);
  if (!fromAddress()) show(tabs[0].dataset.file);
})();
