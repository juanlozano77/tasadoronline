window.dashExtensions = Object.assign({}, window.dashExtensions, {
    default: {
        function0: function(e, ctx) {
            const p = e.target.getLatLng();
            ctx.setProps({
                position: [p.lat, p.lng]
            });
        }
    }
});