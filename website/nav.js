// Copy installation commands and citations without their syntax highlighting.

function copyText(id, btn) {
  var text = document.getElementById(id).textContent;
  var label = btn.textContent;
  var done = function () {
    btn.disabled = true;
    btn.textContent = "Copied!";
    setTimeout(function () {
      btn.textContent = label;
      btn.disabled = false;
    }, 2000);
  };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(done).catch(function () {
      fallbackCopy(text, done);
    });
  } else fallbackCopy(text, done);
}
function fallbackCopy(text, done) {
  var ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  var copied = document.execCommand("copy");
  document.body.removeChild(ta);
  if (copied) done();
  else window.prompt("Copy the selected text", text);
}
