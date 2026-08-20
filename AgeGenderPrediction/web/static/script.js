const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const statusText = document.getElementById("statusText");
const resultImage = document.getElementById("resultImage");
const placeholder = document.getElementById("placeholder");
const resultsBody = document.getElementById("resultsBody");

let selectedFile = null;

dropzone.addEventListener("click", () => fileInput.click());

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    handleFile(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length) {
    handleFile(fileInput.files[0]);
  }
});

function handleFile(file) {
  if (!file.type.startsWith("image/")) {
    statusText.textContent = "Please select a valid image file.";
    return;
  }
  selectedFile = file;
  analyzeBtn.disabled = false;
  statusText.textContent = `Selected: ${file.name}`;
}

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  statusText.textContent = "Analyzing…";
  resultsBody.innerHTML = "";

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || "Analysis failed");
    }

    const data = await response.json();

    resultImage.src = data.annotated_image;
    resultImage.classList.add("visible");
    placeholder.style.display = "none";

    if (data.faces.length === 0) {
      statusText.textContent = "No faces detected in this image.";
    } else {
      statusText.textContent = `Detected ${data.faces.length} face(s).`;
      data.faces.forEach((face, i) => {
        const row = document.createElement("tr");
        row.innerHTML = `
          <td>${i + 1}</td>
          <td>${face.gender}</td>
          <td>${face.gender_confidence}%</td>
          <td>${face.age}</td>
          <td>${face.age_confidence}%</td>
        `;
        resultsBody.appendChild(row);
      });
    }
  } catch (err) {
    statusText.textContent = `Error: ${err.message}`;
  } finally {
    analyzeBtn.disabled = false;
  }
});
