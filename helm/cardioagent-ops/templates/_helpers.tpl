{{/* Nom d'un composant : <release>-<composant>. Usage : include "cardio.svc" (dict "root" . "component" "api-gateway") */}}
{{- define "cardio.svc" -}}
{{- printf "%s-%s" .root.Release.Name .component | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "cardio.selectorLabels" -}}
app.kubernetes.io/name: {{ .component }}
app.kubernetes.io/instance: {{ .root.Release.Name }}
{{- end -}}

{{- define "cardio.labels" -}}
{{ include "cardio.selectorLabels" . }}
app.kubernetes.io/part-of: cardioagent-ops
app.kubernetes.io/managed-by: {{ .root.Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .root.Chart.Name .root.Chart.Version }}
{{- end -}}

{{/* Reference d'image complete. Usage : include "cardio.image" (dict "root" . "image" "api-gateway") */}}
{{- define "cardio.image" -}}
{{- printf "%s/%s:%s" .root.Values.global.registry .image .root.Values.global.tag -}}
{{- end -}}
