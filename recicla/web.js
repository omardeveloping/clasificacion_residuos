const cleanups = new WeakMap();

function encodePhoto(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result.split(",", 2)[1]);
        reader.onerror = () => reject(reader.error);
        reader.readAsDataURL(file);
    });
}

export default function renderRecicla({ parentElement, data, setTriggerValue }) {
    const root = parentElement.querySelector("[data-recicla]");
    cleanups.get(root)?.();
    const previousPage = root.querySelector(".screen")?.className;
    // The application renders this markup with all configurable text escaped.
    root.innerHTML = data.markup;
    const app = root.querySelector(".recicla-app");
    const screen = app.querySelector(".screen");
    if (previousPage && previousPage !== screen.className) {
        root.scrollIntoView({ block: "start" });
        const heading = screen.querySelector("h1");
        heading.tabIndex = -1;
        heading.focus({ preventScroll: true });
    }

    const lifetime = new AbortController();
    const { signal } = lifetime;
    const preview = app.querySelector("[data-photo-preview]");
    const placeholder = app.querySelector("[data-placeholder]");
    const ready = app.querySelector("[data-photo-ready]");
    const video = app.querySelector("[data-camera-video]");
    const cameraControls = app.querySelector("[data-camera-controls]");
    const photoError = app.querySelector("[data-photo-error]");
    const analyze = app.querySelector('[data-action="analyze"]');
    const maxBytes = Number(app.dataset.maxPhotoBytes);
    let file = null;
    let previewUrl = null;
    let stream = null;
    let pending = false;

    function showPhotoError(message) {
        photoError.textContent = message;
        photoError.hidden = !message;
    }

    function stopCamera() {
        stream?.getTracks().forEach(track => track.stop());
        stream = null;
        if (video) {
            video.srcObject = null;
            video.hidden = true;
            cameraControls.hidden = true;
            placeholder.hidden = !preview.hidden;
            ready.hidden = preview.hidden;
        }
    }

    function usePhoto(selected) {
        if (!selected) return;
        if (selected.size > maxBytes) {
            showPhotoError("Elige una foto de hasta 12 MB.");
            return;
        }
        if (selected.type && !["image/jpeg", "image/png", "image/webp"].includes(selected.type)) {
            showPhotoError("Usa una foto JPG, PNG o WebP.");
            return;
        }
        file = selected;
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = URL.createObjectURL(file);
        preview.src = previewUrl;
        preview.hidden = false;
        stopCamera();
        analyze.disabled = false;
        showPhotoError("");
    }

    async function openCamera(button) {
        if (!navigator.mediaDevices?.getUserMedia) {
            app.querySelector("[data-camera-input]").click();
            return;
        }
        showPhotoError("");
        stopCamera();
        button.disabled = true;
        try {
            const opened = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: { ideal: "environment" } },
                audio: false,
            });
            if (signal.aborted || pending) {
                opened.getTracks().forEach(track => track.stop());
                return;
            }
            stream = opened;
            video.srcObject = stream;
            video.hidden = false;
            cameraControls.hidden = false;
            placeholder.hidden = true;
            ready.hidden = true;
            await video.play();
        } catch {
            stopCamera();
            if (!signal.aborted) showPhotoError("No se pudo abrir la cámara. Puedes subir una foto.");
        } finally {
            button.disabled = false;
        }
    }

    function capturePhoto() {
        if (!video.videoWidth || !video.videoHeight) return;
        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext("2d").drawImage(video, 0, 0);
        canvas.toBlob(blob => {
            if (signal.aborted) return;
            if (blob) usePhoto(blob);
            else showPhotoError("No se pudo capturar la foto. Intenta otra vez.");
        }, "image/jpeg", 0.92);
    }

    app.addEventListener("change", event => {
        const field = event.target;
        if (field.matches("[data-image-input], [data-camera-input]")) {
            usePhoto(field.files[0]);
            field.value = "";
        } else if (field.matches('input[name="material"]')) {
            app.querySelector("[data-updated-bin]").textContent = field.dataset.bin;
            app.querySelector('[data-action="save-correction"]').disabled =
                field.value === field.closest("fieldset").dataset.original;
        }
    }, { signal });

    app.addEventListener("click", async event => {
        const button = event.target.closest("button[data-action]");
        if (!button || pending || button.disabled) return;
        const action = button.dataset.action;
        if (action === "open-camera") {
            await openCamera(button);
        } else if (action === "close-camera") {
            stopCamera();
        } else if (action === "capture") {
            capturePhoto();
        } else if (action === "upload") {
            stopCamera();
            app.querySelector("[data-image-input]").click();
        } else if (action === "analyze") {
            pending = true;
            stopCamera();
            analyze.disabled = true;
            analyze.textContent = "Analizando la foto…";
            try {
                const photo = file ? await encodePhoto(file) : null;
                if (!signal.aborted) setTriggerValue("action", { action, photo });
            } catch {
                pending = false;
                analyze.disabled = false;
                analyze.textContent = "Analizar foto";
                showPhotoError("No se pudo leer la foto. Elige otra.");
            }
        } else {
            pending = true;
            stopCamera();
            const payload = { ...button.dataset };
            if (action === "save-correction") {
                payload.category = app.querySelector('input[name="material"]:checked')?.value;
            }
            setTriggerValue("action", payload);
        }
    }, { signal });

    const cleanup = () => {
        lifetime.abort();
        stopCamera();
        if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
    cleanups.set(root, cleanup);
    return cleanup;
}
