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

function formatCount(value) {
    return typeof value === 'number' && Number.isFinite(value) ? String(value) : 'Non fourni';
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
    const abstained = result.rag_abstained === true;
    if (!decision && !abstained) {
        ragResult.append(element('p', 'empty-state', 'Aucune décision RAG n’a été fournie dans la réponse.'));
        return;
    }

    const state = element('div', `rag-status ${abstained ? 'rag-abstained' : 'rag-available'}`);
    const statusLabels = {
        available: 'Contexte disponible',
        no_documents: 'Aucun document récupéré',
        insufficient_relevance: 'Pertinence insuffisante'
    };
    const status = abstained
        ? 'Abstention documentaire'
        : (statusLabels[decision.status] || decision.status || 'Statut non fourni');
    state.append(
        element('span', `status-pill ${abstained ? 'status-abstained' : 'status-completed'}`, status),
        element('p', 'rag-reason', decision.reason ?? 'Motif non fourni.')
    );
    if (abstained) {
        state.append(
            element('p', 'rag-warning-detail', 'L’interprétation médicale n’a pas été réalisée. L’auditeur n’a pas été exécuté.'),
            element('p', 'rag-warning-detail', 'Aucune conclusion clinique n’est disponible et ce résultat n’est pas un rapport médical validé.')
        );
    }
    ragResult.append(state);

    const counts = element('div', 'rag-counts');
    counts.append(
        element('div', 'count-card', `${formatCount(decision?.retrieved_count)} documents récupérés`),
        element('div', 'count-card', `${formatCount(decision?.accepted_count)} documents acceptés`)
    );
    ragResult.append(counts);

    const rawScores = Array.isArray(decision?.raw_scores) ? decision.raw_scores : [];
    if (rawScores.length) {
        const scoreSection = element('section', 'rag-document-section');
        scoreSection.append(
            element('h3', 'rag-section-title', 'Scores des documents récupérés'),
            element('p', 'muted-note', 'Scores de similarité/pertinence du RAG, et non des probabilités cliniques. Les identifiants ne sont pas fournis avec ces scores.')
        );
        const scoreGrid = element('div', 'rag-score-grid');
        rawScores.forEach((score, index) => {
            const card = element('article', 'rag-score-card');
            card.append(
                element('span', 'rag-rank', `Rang ${index + 1}`),
                element('span', 'rag-document-id', 'ID : non fourni'),
                element('strong', 'rag-score', typeof score === 'number' && Number.isFinite(score) ? score.toFixed(3) : 'Non fourni'),
                element('span', 'rag-score-label', 'Score de similarité/pertinence — non probabiliste')
            );
            scoreGrid.append(card);
        });
        scoreSection.append(scoreGrid);
        ragResult.append(scoreSection);
    }

    const documents = Array.isArray(result.retrieved_documents)
        ? result.retrieved_documents.filter((document) => document && typeof document === 'object')
        : [];
    const acceptedSection = element('section', 'rag-document-section');
    acceptedSection.append(element('h3', 'rag-section-title', 'Documents acceptés'));
    if (!documents.length) {
        acceptedSection.append(element(
            'p',
            'empty-state',
            Number(decision?.accepted_count) === 0
                ? 'Aucun document n’a été accepté.'
                : 'Aucun détail de document accepté n’a été transmis.'
        ));
    } else {
        const list = element('div', 'document-list');
        documents.forEach((document, index) => {
            const card = element('article', 'document-card');
            card.append(element('span', 'rag-rank', `Rang ${index + 1}`));
            card.append(element('h4', '', document.title || 'Document accepté'));
            appendValue(card, 'Identifiant', document.id || 'Non fourni');
            appendValue(
                card,
                'Score de similarité/pertinence (non probabiliste)',
                typeof document.score === 'number' && Number.isFinite(document.score)
                    ? document.score.toFixed(3)
                    : 'Non fourni'
            );
            appendValue(card, 'Source', document.source || 'Non fournie');
            if (document.content) card.append(element('p', 'document-content', document.content));
            list.append(card);
        });
        acceptedSection.append(list);
    }
    ragResult.append(acceptedSection);
}

function renderReport(result) {
    reportResult.replaceChildren();
    const approved = result.approved === true;
    const abstained = result.rag_abstained === true;
    const status = abstained
        ? 'Abstention documentaire'
        : (approved ? 'Audit approuvé' : 'Non approuvé par l’audit');
    reportResult.append(element('p', `report-status ${approved && !abstained ? 'badge-positive' : 'badge-warning'}`, status));

    if (abstained) {
        reportResult.append(element(
            'p',
            'report-abstention',
            'Aucune conclusion clinique n’a été établie. L’interprétation médicale n’a pas été réalisée et ce contenu n’est pas un rapport médical validé.'
        ));
    }

    const addSection = (title, entries) => {
        const section = element('section', 'report-section');
        section.append(element('h3', 'report-section-title', title));
        const details = element('dl', 'data-list report-data-list');
        entries.forEach(([label, value]) => appendValue(details, label, value));
        if (!details.childElementCount) return;
        section.append(details);
        reportResult.append(section);
    };

    addSection('Demande et analyse documentaire', [
        ['Demande', result.question],
        ['Résumé de l’analyse', result.analyst_output?.problem_summary],
        ['Caractéristiques relevées', result.analyst_output?.key_symptoms_and_features],
        ['Requête documentaire', result.analyst_output?.rag_search_query],
        ['Motif de la décision RAG', result.rag_decision?.reason],
        ['Documents récupérés', formatCount(result.rag_decision?.retrieved_count)],
        ['Documents acceptés', formatCount(result.rag_decision?.accepted_count)]
    ]);

    const audio = result.audio_context;
    addSection('Résultats audio', audio ? [
        ['Classe prédite', audio.predicted_class],
        ['Score du modèle (non probabiliste)', audio.score?.value],
        ['Cycles détectés', audio.n_cycles],
        ['Durée du signal (secondes)', audio.signal_duration_seconds]
    ] : [['Résultat', 'Aucun résultat audio transmis.']]);

    const cardiologist = result.cardiologist_output;
    addSection('Sortie du cardiologue', abstained ? [
        ['Conclusion clinique', 'Aucune : interprétation non réalisée en raison de l’abstention documentaire.']
    ] : (cardiologist ? [
        ['Interprétation assistée', cardiologist.auscultation_summary],
        ['Références documentaires', cardiologist.esc_guideline_references],
        ['Hypothèses différentielles', cardiologist.differential_diagnosis],
        ['Étapes de suivi retournées', cardiologist.recommended_next_steps],
        ['Confiance retournée (non assimilée à une probabilité clinique)', cardiologist.confidence_score]
    ] : [['Résultat', 'Aucune sortie du cardiologue retournée.']]));

    const audit = result.audit_output;
    addSection('Audit', abstained
        ? [['État', 'Non exécuté après abstention documentaire.']]
        : (audit ? [
            ['Résultat', audit.approved ? 'Approuvé' : 'Non approuvé'],
            ['Notes', audit.critique_notes]
        ] : [['Résultat', 'Aucune sortie d’audit retournée.']]));

    addSection('Exécution', [
        ['Mode d’exécution', result.execution_mode],
        ['Révisions après audit', result.total_retries]
    ]);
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
