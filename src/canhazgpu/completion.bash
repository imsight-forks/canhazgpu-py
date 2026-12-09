# Bash completion for canhazgpu-py and chg-py.
# Workload delegation adapted from upstream autocomplete_canhazgpu.sh (Apache-2.0).
_canhazgpu_py_complete() {
    local current="${COMP_WORDS[COMP_CWORD]}" item separator=-1 has_run=0
    local index
    COMPREPLY=()
    for ((index = 1; index < COMP_CWORD; index++)); do
        case "${COMP_WORDS[index]}" in
            run) has_run=1 ;;
            --)
                if ((has_run)); then separator=$index; fi
                break ;;
        esac
    done
    if ((separator >= 0)); then
        if ((COMP_CWORD == separator + 1)); then
            mapfile -t COMPREPLY < <(compgen -c -- "$current")
            return
        fi
        local -a words=("${COMP_WORDS[@]:separator+1}")
        local COMP_CWORD=$((COMP_CWORD - separator - 1))
        local -a COMP_WORDS=("${words[@]}")
        local COMP_LINE="${words[*]}" COMP_POINT
        COMP_POINT=${#COMP_LINE}
        local target="${words[0]}" spec handler
        if declare -F _completion_loader >/dev/null; then
            _completion_loader "$target" 2>/dev/null
        fi
        spec=$(complete -p -- "$target" 2>/dev/null)
        if [[ "$spec" =~ -F[[:space:]]+([^[:space:]]+) ]]; then
            handler="${BASH_REMATCH[1]}"
            if [[ "$handler" != _canhazgpu_py_complete ]] && declare -F -- "$handler" >/dev/null; then
                "$handler" "$target" "$current" "${words[COMP_CWORD-1]}"
            fi
        fi
        if ((${#COMPREPLY[@]} == 0)); then
            mapfile -t COMPREPLY < <(compgen -f -- "$current")
        fi
        return
    fi

    local executable="${COMP_WORDS[0]}" completion_variable=_CANHAZGPU_PY_COMPLETE
    local kind
    if [[ ${executable##*/} == chg-py ]]; then completion_variable=_CHG_PY_COMPLETE; fi
    while IFS=, read -r kind item; do
        case "$kind" in
            plain) COMPREPLY+=("$item") ;;
            file) compopt -o default ;;
            dir) compopt -o dirnames ;;
        esac
    done < <(env "$completion_variable=bash_complete" "COMP_WORDS=${COMP_WORDS[*]}" "COMP_CWORD=$COMP_CWORD" "$executable")
}
complete -F _canhazgpu_py_complete -o default -o bashdefault canhazgpu-py chg-py
