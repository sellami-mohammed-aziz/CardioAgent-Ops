const form = document.getElementById('pcgForm');
const fileInput = document.getElementById('fileInput');
const fileInfo = document.getElementById('fileInfo');
const questionInput = document.getElementById('questionInput');
const submitButton = document.getElementById('submitButton');
const requestStatus = document.getElementById('requestStatus');
const dashboard = document.getElementById('dashboard');
const audioResult = document.getElementById('audioResult');
const agentResults = document.getElementById('agentResults');
const ragResult = document.getElementById('ragResult');
const reportResult = document.getElementById('reportResult');
const dropzone = document.getElementById('dropzone');

function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
}

function appendValue(parent, label, value) {
    if (value === undefined || value === null || value === '') return;
    const row = element('div', 'data-row');
    row.append(element('dt', '', label));
    const valueNode = element('dd');
    if (Array.isArray(value)) {
        if (value.length === 0) return;
        const list = element('ul', 'compact-list');
        value.forEach((item) => list.append(element('li', '', item)));
        valueNode.append(list);
    } else {
        valueNode.textContent = String(value);
    }
    row.append(valueNode);
    parent.append(row);
}

function metric(parent, label, value) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return;
    const row = element('div', 'metric-row');
    const heading = element('div', 'metric-heading');
    heading.append(element('span', '', label));
    heading.append(element('strong', '', value.toFixed(3)));
    const bar = element('div', 'metric-track');
    bar.setAttribute('role', 'img');
    bar.setAttribute('aria-label', `${label}: ${value.toFixed(3)} sur une échelle de 0 à 1`);
    const fill = element('span', 'metric-fill');
    fill.style.width = `${Math.max(0, Math.min(1, value)) * 100}%`;
    bar.append(fill);
    row.append(heading, bar);
    parent.append(row);
}

function renderAudio(result) {
    audioResult.replaceChildren();
    const context = result.audio_context;
    if (!context) {
        audioResult.append(element('p', 'empty-state', 'Aucun résultat Audio Engine n’a été retourné.'));
        return;
    }

    const score = context.score || {};
    const summary = element('div', 'audio-summary');
    const label = context.predicted_class === 'abnormal' ? 'Anormal' : 'Normal';
    const resultBadge = element('span', `result-badge ${context.predicted_class === 'abnormal' ? 'badge-warning' : 'badge-positive'}`, label);
    const scoreValue = typeof score.value === 'number' ? score.value.toFixed(3) : 'Non fourni';
    summary.append(
        element('p', 'result-overline', 'Classe prédite'),
        resultBadge,
        element('p', 'score-title', 'Score du modèle'),
        element('p', 'score-value', scoreValue)
    );
    if (typeof score.value === 'number') metric(summary, 'Score (échelle du modèle, non probabiliste)', score.value);
    audioResult.append(summary);

    const details = element('dl', 'data-list audio-details');
    appendValue(details, 'Seuil de classification', score.threshold);
    appendValue(details, 'Point de fonctionnement', score.operating_point);
    appendValue(details, 'Base du seuil', score.threshold_basis);
    appendValue(details, 'Cycles détectés', context.n_cycles);
    appendValue(details, 'Fallback MFCC26 utilisé', context.fallback_used ? 'Oui' : 'Non');
    appendValue(details, 'Durée du signal (secondes)', context.signal_duration_seconds);
    audioResult.append(details);

    const memberScores = Object.entries(context.member_scores || {});
    const percentiles = Object.entries(context.member_percentiles || {});
    if (memberScores.length || percentiles.length) {
        const grid = element('div', 'model-grid');
        memberScores.forEach(([name, value]) => {
            const card = element('div', 'model-card');
            card.append(element('span', 'model-name', name));
            metric(card, 'Score', value);
            if (typeof context.member_percentiles?.[name] === 'number') {
                metric(card, 'Percentile de référence', context.member_percentiles[name]);
            }
            grid.append(card);
        });
        audioResult.append(grid);
    }
    if (context.fallback_used) {
        const fallback = element('p', 'muted-note', 'Score de repli MFCC26 (valeur fournie par le modèle, pas une probabilité).');
        fallback.append(element('strong', '', ` ${Number(context.mfcc26_fallback_score).toFixed(3)}`));
        audioResult.append(fallback);
    }
    audioResult.append(element('p', 'muted-note', 'Le contrat Audio Engine ne fournit ni probabilités par classe ni champ best_model. Ces valeurs ne sont donc pas estimées ici.'));
}

function renderAgent(name, role, status, data) {
    const card = element('article', 'agent-card');
    const heading = element('div', 'agent-heading');
    heading.append(element('div', 'agent-name', name), element('span', `status-pill status-${status}`, statusLabel(status)));
    card.append(heading, element('p', 'agent-role', role));
    const details = element('dl', 'data-list');
    data.forEach(([label, value]) => appendValue(details, label, value));
    if (details.childElementCount) card.append(details);
    agentResults.append(card);
}

function statusLabel(status) {
    const labels = {
        completed: 'Terminé',
        abstained: 'Abstention',
        skipped: 'Non exécuté',
        unavailable: 'Non disponible'
    };
    return labels[status] || 'Non disponible';
}

function renderAgents(result) {
    agentResults.replaceChildren();
    const audio = result.audio_context;
    const analyst = result.analyst_output;
    const cardiologist = result.cardiologist_output;
    const auditor = result.audit_output;
    const ragAbstained = result.rag_abstained === true;

    renderAgent(
        'Agent Audio',
        'Classification acoustique du signal PCG.',
        audio ? 'completed' : 'skipped',
        audio ? [
            ['Classe', audio.predicted_class],
            ['Score du modèle (non probabiliste)', audio.score?.value]
        ] : [['Résultat', 'Aucun résultat audio transmis.']]
    );
    renderAgent(
        'Analyste',
        'Synthèse de la demande et formulation de la recherche documentaire.',
        analyst ? 'completed' : 'unavailable',
        analyst ? [
            ['Résumé', analyst.problem_summary],
            ['Caractéristiques relevées', analyst.key_symptoms_and_features],
            ['Requête RAG', analyst.rag_search_query],
            ['Niveau d’urgence retourné', analyst.urgency_level]
        ] : [['Résultat', 'Aucune sortie Analyste retournée.']]
    );
    renderAgent(
        'Cardiologue',
        'Interprétation assistée à partir du contexte et des références acceptées.',
        cardiologist ? (cardiologist.abstained ? 'abstained' : 'completed') : 'unavailable',
        cardiologist ? [
            ['Synthèse', cardiologist.auscultation_summary],
            ['Références ESC', cardiologist.esc_guideline_references],
            ['Hypothèses différentielles', cardiologist.differential_diagnosis],
            ['Étapes de suivi retournées', cardiologist.recommended_next_steps],
            ['Niveau de confiance retourné', cardiologist.confidence_score],
            ['Abstention', cardiologist.abstained ? 'Oui' : 'Non']
        ] : [[
            'Résultat',
            ragAbstained ? 'Le pipeline s’est arrêté après la décision RAG.' : 'Aucune sortie Cardiologue retournée.'
        ]]
    );
    renderAgent(
        'Auditeur',
        'Contrôle d’ancrage documentaire, de sécurité et de conformité.',
        auditor ? 'completed' : (ragAbstained ? 'skipped' : 'unavailable'),
        auditor ? [
            ['Approuvé', auditor.approved ? 'Oui' : 'Non'],
            ['Ancré dans le RAG', auditor.rag_grounded ? 'Oui' : 'Non'],
            ['Conforme aux règles de sécurité', auditor.safety_compliant ? 'Oui' : 'Non'],
            ['Score d’audit', auditor.score],
            ['Notes', auditor.critique_notes]
        ] : [['Résultat', ragAbstained ? 'Non exécuté après abstention du RAG.' : 'Aucune sortie Auditeur retournée.']]
    );
}

function renderRag(result) {
    ragResult.replaceChildren();
    const decision = result.rag_decision;
    if (!decision) {
        ragResult.append(element('p', 'empty-state', 'Aucune décision RAG n’a été fournie dans la réponse.'));
        return;
    }
    const state = element('div', `rag-status ${decision.status === 'available' ? 'rag-available' : 'rag-abstained'}`);
    state.append(
        element('span', 'status-pill', decision.status),
        element('p', '', decision.reason || 'Aucun détail fourni.')
    );
    ragResult.append(state);

    const counts = element('div', 'rag-counts');
    counts.append(
        element('div', 'count-card', `${decision.retrieved_count ?? 0} documents récupérés`),
        element('div', 'count-card', `${decision.accepted_count ?? 0} documents acceptés`)
    );
    ragResult.append(counts);
    if (Array.isArray(decision.raw_scores) && decision.raw_scores.length) {
        const scoreList = element('dl', 'data-list');
        appendValue(scoreList, 'Scores de pertinence retournés', decision.raw_scores.map((score) =>
            typeof score === 'number' && Number.isFinite(score) ? score.toFixed(3) : score
        ));
        ragResult.append(scoreList);
    }
    if (result.rag_abstained) {
        ragResult.append(element('p', 'abstention-notice', 'Le seuil de pertinence documentaire n’a pas été satisfait. Le pipeline s’est abstenu; aucune interprétation ne doit être considérée comme validée.'));
    }

    const documents = Array.isArray(result.retrieved_documents) ? result.retrieved_documents : [];
    if (!documents.length) {
        ragResult.append(element('p', 'empty-state', 'Aucun document pertinent accepté n’est disponible.'));
        return;
    }
    const list = element('div', 'document-list');
    documents.forEach((document) => {
        const card = element('article', 'document-card');
        card.append(
            element('h3', '', document.title || document.id || 'Document ESC'),
            element('p', 'document-source', document.source || 'Source non fournie')
        );
        if (typeof document.score === 'number') {
            card.append(element('p', 'document-score', `Score de pertinence : ${document.score.toFixed(3)}`));
        }
        if (document.content) card.append(element('p', 'document-content', document.content));
        list.append(card);
    });
    ragResult.append(list);
}

function renderReport(result) {
    reportResult.replaceChildren();
    const approved = result.approved === true;
    const status = result.rag_abstained
        ? 'Abstention documentaire'
        : (approved ? 'Audit approuvé' : 'Non approuvé par l’audit');
    reportResult.append(element('p', `report-status ${approved && !result.rag_abstained ? 'badge-positive' : 'badge-warning'}`, status));

    if (result.question) appendValue(reportResult, 'Demande', result.question);
    const analyst = result.analyst_output;
    if (analyst?.problem_summary) appendValue(reportResult, 'Résumé de l’analyse', analyst.problem_summary);
    const audio = result.audio_context;
    if (audio) {
        appendValue(reportResult, 'Résultat audio', `${audio.predicted_class} — score ${audio.score?.value ?? 'non fourni'} (non probabiliste)`);
    }
    const cardiologist = result.cardiologist_output;
    if (cardiologist) {
        appendValue(reportResult, 'Interprétation', cardiologist.auscultation_summary);
        appendValue(reportResult, 'Références documentaires', cardiologist.esc_guideline_references);
        appendValue(reportResult, 'Éléments de suivi retournés', cardiologist.recommended_next_steps);
        appendValue(reportResult, 'Confiance retournée', cardiologist.confidence_score);
    }
    const audit = result.audit_output;
    if (audit) {
        appendValue(reportResult, 'Résultat de l’audit', audit.approved ? 'Approuvé' : 'Non approuvé');
        appendValue(reportResult, 'Notes de l’audit', audit.critique_notes);
    }
    appendValue(reportResult, 'Mode d’exécution', result.execution_mode);
    appendValue(reportResult, 'Révisions après audit', result.total_retries);
}

function showRequestStatus(message, kind) {
    requestStatus.hidden = false;
    requestStatus.className = `request-status ${kind || ''}`;
    requestStatus.textContent = message;
}

function describeError(statusCode, detail) {
    const text = typeof detail === 'string' ? detail : JSON.stringify(detail);
    const lower = text.toLowerCase();
    if (statusCode === 400 || statusCode === 415 || statusCode === 422) {
        return `Fichier ou formulaire invalide : ${text}`;
    }
    if (statusCode === 504) return `Le délai d’analyse a été dépassé. ${text}`;
    if (lower.includes('audio engine')) return `Erreur de communication ou d’analyse Audio Engine : ${text}`;
    if (lower.includes('qdrant') || lower.includes('rag')) return `Erreur de recherche documentaire (RAG/Qdrant) : ${text}`;
    if (lower.includes('ollama') || lower.includes('llm')) return `Erreur du modèle LLM : ${text}`;
    if (statusCode >= 500) return `Le pipeline Orchestrator n’a pas abouti. Aucun rapport validé n’est disponible. ${text}`;
    return `L’analyse a échoué : ${text}`;
}

fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    dropzone.classList.toggle('has-file', Boolean(file));
    fileInfo.textContent = file
        ? `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} Mo`
        : 'Aucun fichier sélectionné';
});

dropzone.addEventListener('dragover', (event) => {
    event.preventDefault();
    dropzone.classList.add('is-dragging');
});
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('is-dragging'));
dropzone.addEventListener('drop', (event) => {
    event.preventDefault();
    dropzone.classList.remove('is-dragging');
    if (event.dataTransfer?.files?.length) {
        fileInput.files = event.dataTransfer.files;
        fileInput.dispatchEvent(new Event('change'));
    }
});

form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const file = fileInput.files?.[0];
    if (!file) {
        showRequestStatus('Sélectionnez un fichier WAV avant de lancer l’analyse.', 'error');
        return;
    }
    if (!file.name.toLowerCase().endsWith('.wav')) {
        showRequestStatus('Format non pris en charge par l’interface : sélectionnez un fichier .wav.', 'error');
        fileInput.focus();
        return;
    }

    dashboard.hidden = true;
    requestStatus.hidden = false;
    requestStatus.className = 'request-status loading';
    requestStatus.replaceChildren(element('span', 'spinner'), element('span', '', 'Analyse complète en cours. Les états des agents seront confirmés à la réception de leur réponse.'));
    submitButton.disabled = true;
    fileInput.disabled = true;
    questionInput.disabled = true;
    submitButton.classList.add('is-loading');

    const payload = new FormData();
    payload.append('question', questionInput.value);
    payload.append('audio', file, file.name);
    try {
        const response = await fetch('/orchestrate_with_audio', { method: 'POST', body: payload });
        let body;
        try {
            body = await response.json();
        } catch {
            throw new Error('Le Gateway a retourné une réponse illisible.');
        }
        if (!response.ok) {
            throw new Error(describeError(response.status, body?.detail ?? body));
        }
        renderAudio(body);
        renderAgents(body);
        renderRag(body);
        renderReport(body);
        dashboard.hidden = false;
        showRequestStatus(
            body.rag_abstained
                ? 'Analyse terminée avec abstention documentaire. Aucun rapport clinique validé.'
                : (body.approved ? 'Analyse terminée. Le résultat reste une aide à l’analyse.' : 'Analyse terminée, mais le rapport n’a pas été approuvé par l’audit.'),
            body.approved && !body.rag_abstained ? 'success' : 'warning'
        );
    } catch (error) {
        showRequestStatus(error.message || 'Erreur inattendue pendant l’analyse.', 'error');
    } finally {
        submitButton.disabled = false;
        fileInput.disabled = false;
        questionInput.disabled = false;
        submitButton.classList.remove('is-loading');
    }
});

document.getElementById('copyReport').addEventListener('click', async () => {
    try {
        await navigator.clipboard.writeText(`${reportResult.innerText}\n\n${document.querySelector('.disclaimer').innerText}`);
        showRequestStatus('Le rapport affiché a été copié.', 'success');
    } catch {
        showRequestStatus('Impossible d’accéder au presse-papiers dans ce navigateur.', 'error');
    }
});

document.getElementById('printReport').addEventListener('click', () => window.print());
