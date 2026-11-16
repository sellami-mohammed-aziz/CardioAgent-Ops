const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const form = document.getElementById('pcgForm');

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
        fileInfo.textContent = 'Fichier : ' + fileInput.files[0].name;
    } else {
        fileInfo.textContent = '';
    }
});

// Au clic sur "Analyser"
form.addEventListener('submit', () => {
    if (fileInput.files.length > 0) {
        console.log('Analyse du fichier :', fileInput.files[0].name);
    }
});