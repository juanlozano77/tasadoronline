(function () {
  function avisar() { window.dispatchEvent(new Event('resize')); }
  function vigilar() {
    document.querySelectorAll('.leaflet-container').forEach(function (el) {
      if (el._vigilado) return;
      el._vigilado = true;
      var espera;
      new ResizeObserver(function () { clearTimeout(espera); espera = setTimeout(avisar, 100); }).observe(el);
      avisar();
    });
  }
  setInterval(vigilar, 800);
})();
