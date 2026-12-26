; setup.exe: ask, then stop a running brain and clear its old Python folder, before any file is
; copied (#967).
;
; The brain runs from $INSTDIR\python-runtime, and Windows locks running files, so copying would
; stop at an error box. Since 0.0.43 the app stops the brain before it starts this installer. An
; app on 0.0.42 does not, and neither does someone who runs setup.exe by hand.
;
; Nothing is stopped without a yes. A silent install (/S) can't be asked, so it ends unchanged.

; Resolved here: inside the macro it would be the folder of Tauri's installer script.
!define STOP_BRAIN_SCRIPT "${__FILEDIR__}\stop-brain.ps1"

!macro RunStopBrain ARGS
  nsExec::ExecToLog '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\stop-brain.ps1" -Runtime "$INSTDIR\python-runtime" ${ARGS}'
  Pop $R9
!macroend

!macro NSIS_HOOK_PREINSTALL
  ${If} ${FileExists} "$INSTDIR\python-runtime\python.exe"
    InitPluginsDir
    File "/oname=$PLUGINSDIR\stop-brain.ps1" "${STOP_BRAIN_SCRIPT}"
    !insertmacro RunStopBrain ""
    ${If} $R9 == 10
      MessageBox MB_YESNO|MB_ICONQUESTION "Companion Emergence is still running in the background. It has to stop before the update. Stop it now?" /SD IDNO IDYES stop_brain
        SetErrorLevel 1
        Quit
      stop_brain:
      DetailPrint "Stopping Companion Emergence. This can take a few minutes."
      !insertmacro RunStopBrain "-Stop"
      ${If} $R9 != 0
        MessageBox MB_OK|MB_ICONSTOP "Companion Emergence could not be stopped, so nothing was updated. Restart the computer and try again." /SD IDOK
        SetErrorLevel 1
        Quit
      ${EndIf}
    ${EndIf}
    ; setup.exe only copies over what is there. Files the new version no longer has would stay, the
    ; old version's package record among them, and the brain would go by the old version. Nothing of
    ; the user is in this folder: personas and brain updates are under KINDLED_HOME.
    RMDir /r "$INSTDIR\python-runtime"
  ${EndIf}
!macroend
