let chart = null;
let latestResult = null;

function getInputData() {
    const fields = [
        { id: "age", label: "Age" },
        { id: "sex", label: "Sex" },
        { id: "cp", label: "Chest Pain Type" },
        { id: "bp", label: "Blood Pressure" },
        { id: "chol", label: "Cholesterol" },
        { id: "fbs", label: "Fasting Blood Sugar" },
        { id: "ecg", label: "ECG Result" },
        { id: "hr", label: "Max Heart Rate" },
        { id: "angina", label: "Exercise Angina" },
        { id: "oldpeak", label: "ST Depression" },
        { id: "slope", label: "Slope" },
        { id: "ca", label: "Number of Vessels" },
        { id: "thal", label: "Thallium" }
    ];

    let values = [];
    let summary = "<ul>";

    for (let field of fields) {
        const element = document.getElementById(field.id);
        const value = element.value;

        if (value === "") {
            alert("Please fill all fields.");
            return null;
        }

        values.push(Number(value));

        let displayValue = value;

        if (element.tagName === "SELECT") {
            displayValue = element.options[element.selectedIndex].text;
        }

        summary += `<li><strong>${field.label}:</strong> ${displayValue}</li>`;
    }

    summary += "</ul>";

    return { values, summary };
}

function validateInput(data) {
    if (data[0] < 30 || data[0] > 100) {
        alert("Age must be between 30 and 100.");
        return false;
    }

    if (data[3] < 80 || data[3] > 200) {
        alert("Blood Pressure must be between 80 and 200.");
        return false;
    }

    if (data[4] < 100 || data[4] > 600) {
        alert("Cholesterol must be between 100 and 600.");
        return false;
    }

    if (data[7] < 60 || data[7] > 220) {
        alert("Max Heart Rate must be between 60 and 220.");
        return false;
    }

    if (data[9] < 0 || data[9] > 10) {
        alert("ST Depression must be between 0 and 10.");
        return false;
    }

    return true;
}

function getRiskBadge(prob) {
    if (prob < 0.3) {
        return `<span style="
            display:inline-block;
            padding:8px 14px;
            border-radius:999px;
            background:rgba(40,167,69,0.20);
            color:#8dffb0;
            font-weight:700;
        ">Low Risk</span>`;
    }

    if (prob < 0.7) {
        return `<span style="
            display:inline-block;
            padding:8px 14px;
            border-radius:999px;
            background:rgba(255,193,7,0.20);
            color:#ffe08a;
            font-weight:700;
        ">Moderate Risk</span>`;
    }

    return `<span style="
        display:inline-block;
        padding:8px 14px;
        border-radius:999px;
        background:rgba(220,53,69,0.20);
        color:#ff9cab;
        font-weight:700;
    ">High Risk</span>`;
}

function previewInputs() {
    const inputData = getInputData();
    if (!inputData) return;

    document.getElementById("summaryBox").innerHTML = inputData.summary;
    document.getElementById("resultBox").innerHTML = `
        <div style="text-align:center; padding: 20px 10px;">
            <h3 style="margin-bottom:10px;">Input Preview Ready</h3>
            <p style="margin-bottom:0;">Your patient data has been captured successfully. Click <strong>Predict Disease</strong> to continue.</p>
        </div>
    `;
}

function drawChart(probability) {
    const canvas = document.getElementById("probChart");
    if (!canvas) return;

    const ctx = canvas.getContext("2d");

    if (chart) {
        chart.destroy();
    }

    chart = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: ["Risk Probability", "Remaining"],
            datasets: [{
                data: [probability * 100, 100 - (probability * 100)],
                backgroundColor: ["#ff6384", "#36a2eb"],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            cutout: "70%",
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        color: "#ffffff",
                        font: {
                            size: 13
                        }
                    }
                }
            }
        }
    });
}

async function refreshHistoryTable() {
    try {
        const response = await fetch("/history_data");
        const result = await response.json();

        if (!response.ok) {
            console.error("Failed to load history.");
            return;
        }

        const tbody = document.getElementById("historyTableBody");
        if (!tbody) return;

        const sexMap = { "1": "Male", "0": "Female" };
        const cpMap = {
            "1": "Typical Angina",
            "2": "Atypical Angina",
            "3": "Non-anginal Pain",
            "4": "Asymptomatic"
        };
        const fbsMap = { "1": "> 120", "0": "≤ 120" };
        const ecgMap = {
            "0": "Normal",
            "1": "ST-T abnormality",
            "2": "Left ventricular hypertrophy"
        };
        const anginaMap = { "1": "Yes", "0": "No" };
        const slopeMap = {
            "1": "Upsloping",
            "2": "Flat",
            "3": "Downsloping"
        };
        const thalMap = {
            "3": "Normal",
            "6": "Fixed defect",
            "7": "Reversible defect"
        };

        if (!result.history || result.history.length === 0) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="18">No prediction history available yet.</td>
                </tr>
            `;
            return;
        }

        tbody.innerHTML = result.history.map(row => `
            <tr>
                <td>${row.account_record_id}</td>
                <td>${row.age}</td>
                <td>${sexMap[String(row.sex)] || row.sex}</td>
                <td>${cpMap[String(row.cp)] || row.cp}</td>
                <td>${row.bp}</td>
                <td>${row.chol}</td>
                <td>${fbsMap[String(row.fbs)] || row.fbs}</td>
                <td>${ecgMap[String(row.ecg)] || row.ecg}</td>
                <td>${row.hr}</td>
                <td>${anginaMap[String(row.angina)] || row.angina}</td>
                <td>${row.oldpeak}</td>
                <td>${slopeMap[String(row.slope)] || row.slope}</td>
                <td>${row.ca}</td>
                <td>${thalMap[String(row.thal)] || row.thal}</td>
                <td>${row.disease}</td>
                <td>${row.risk_level}</td>
                <td>${Number(row.probability).toFixed(4)}</td>
                <td>${row.created_at}</td>
            </tr>
        `).join("");

    } catch (error) {
        console.error("Error refreshing history:", error);
    }
}

async function predictDisease() {
    const inputData = getInputData();
    if (!inputData) return;

    if (!validateInput(inputData.values)) return;

    document.getElementById("summaryBox").innerHTML = inputData.summary;
    document.getElementById("resultBox").innerHTML = `
        <div style="text-align:center; padding: 30px 10px;">
            <h3 style="margin-bottom:10px;">Processing Prediction...</h3>
            <p>Please wait while the model analyzes the patient data.</p>
        </div>
    `;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ features: inputData.values })
        });

        const result = await response.json();

        if (!response.ok) {
            document.getElementById("resultBox").innerHTML = `
                <div style="color:#ffb3c1; font-weight:600;">
                    Error: ${result.error || "Prediction failed."}
                </div>
            `;
            return;
        }

       

        latestResult = result;

        const probabilityValue = Number(result.probability);
        const probabilityPercent = (probabilityValue * 100).toFixed(2);

        let riskSection = "";
        if (result.disease === "Yes" && result.risk_factors && result.risk_factors.length > 0) {
            const riskHtml = result.risk_factors
                .map(risk => `<li>${risk}</li>`)
                .join("");

            riskSection = `
                <div>
                    <h4 style="margin-bottom:10px;">Detected Risk Factors</h4>
                    <ul>${riskHtml}</ul>
                </div>
            `;
        }

        let rulesSection = "";
        if (result.disease === "Yes" && result.rules && result.rules.length > 0) {
            rulesSection = `
                <div style="margin-top:20px;">
                    <h4 style="margin-bottom:14px;">Top Risk Patterns</h4>
                    <div style="display:flex; flex-direction:column; gap:14px;">
                        ${result.rules.map(rule => `
                            <div style="
                                background: rgba(255,255,255,0.08);
                                border: 1px solid rgba(255,255,255,0.10);
                                border-radius: 16px;
                                padding: 16px;
                                box-shadow: 0 10px 24px rgba(0,0,0,0.15);
                            ">
                                <div style="
                                    font-size: 15px;
                                    font-weight: 700;
                                    color: #ffffff;
                                    margin-bottom: 10px;
                                    line-height: 1.6;
                                ">
                                    ${rule.antecedents}
                                    <span style="
                                        display:inline-block;
                                        margin: 0 8px;
                                        color: #7fd6ff;
                                        font-weight: 800;
                                    ">→</span>
                                    ${rule.consequents}
                                </div>

                                <div style="
                                    display:grid;
                                    grid-template-columns: repeat(3, 1fr);
                                    gap: 10px;
                                    margin-top: 10px;
                                ">
                                    <div style="
                                        background: rgba(0,198,255,0.12);
                                        border-radius: 12px;
                                        padding: 10px;
                                        text-align: center;
                                    ">
                                        <div style="font-size:12px; color:#cfefff;">Support</div>
                                        <div style="font-size:16px; font-weight:700; color:#ffffff;">
                                            ${Number(rule.support).toFixed(3)}
                                        </div>
                                    </div>

                                    <div style="
                                        background: rgba(40,167,69,0.12);
                                        border-radius: 12px;
                                        padding: 10px;
                                        text-align: center;
                                    ">
                                        <div style="font-size:12px; color:#d8ffe4;">Confidence</div>
                                        <div style="font-size:16px; font-weight:700; color:#ffffff;">
                                            ${Number(rule.confidence).toFixed(3)}
                                        </div>
                                    </div>

                                    <div style="
                                        background: rgba(255,193,7,0.12);
                                        border-radius: 12px;
                                        padding: 10px;
                                        text-align: center;
                                    ">
                                        <div style="font-size:12px; color:#fff2c4;">Lift</div>
                                        <div style="font-size:16px; font-weight:700; color:#ffffff;">
                                            ${Number(rule.lift).toFixed(3)}
                                        </div>
                                    </div>
                                </div>
                            </div>
                        `).join("")}
                    </div>
                </div>
            `;
        }
        document.getElementById("resultBox").innerHTML = `
            <div style="display:flex; flex-direction:column; gap:16px;">
                <div>
                    <h3 style="margin-bottom:8px;">Prediction Completed</h3>
                    <p><strong>Disease Prediction:</strong> ${result.disease}</p>
                    <p>
                        <strong>Risk Level:</strong>
                        ${getRiskBadge(probabilityValue)}
                        <span style="margin-left:10px; font-weight:600;">
                            (${probabilityPercent}%)
                        </span>
                    </p>
                </div>

                ${riskSection}
                ${rulesSection}

                <button type="button" onclick="downloadReportFromUI()" style="
                    margin-top:10px;
                    border:none;
                    border-radius:12px;
                    padding:12px 16px;
                    background:linear-gradient(135deg,#0072ff,#00c6ff);
                    color:white;
                    font-weight:700;
                    cursor:pointer;
                ">
                    Download Report
                </button>
            </div>
        `;

        drawChart(probabilityValue);
        await refreshHistoryTable();

    } catch (error) {
        document.getElementById("resultBox").innerHTML = `
            <div style="color:#ffb3c1; font-weight:600;">
                Error while connecting to server.
            </div>
        `;
        console.error(error);
    }
}

function downloadReport(result) {
    fetch("/download_report", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(result)
    })
    .then(response => {
        if (!response.ok) {
            throw new Error("Failed to generate report.");
        }
        return response.blob();
    })
    .then(blob => {
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "heart_disease_report.pdf";
        document.body.appendChild(a);
        a.click();
        a.remove();
        window.URL.revokeObjectURL(url);
    })
    .catch(error => {
        console.error(error);
        alert("Failed to generate report.");
    });
}

function downloadReportFromUI() {
    if (!latestResult) {
        alert("No prediction result available yet.");
        return;
    }

    downloadReport(latestResult);
}

function clearOutput() {
    document.getElementById("resultBox").innerHTML = "Waiting for prediction...";
    document.getElementById("summaryBox").innerHTML = "No data entered yet.";
    latestResult = null;

    if (chart) {
        chart.destroy();
        chart = null;
    }
}

function clearFormAndOutput() {
    const form = document.getElementById("predictionForm");
    if (form) {
        form.reset();
    }
    clearOutput();
}