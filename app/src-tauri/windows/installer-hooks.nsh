; setup.exe: ask, then stop a running brain before anything of the old version is removed, and
; clear its Python folder before the new files are copied (#967).
;
; The brain runs from $INSTDIR\python-runtime, and Windows locks running files, so copying would
; stop at an error box. Since 0.0.43 the app stops the brain before it starts this installer. An
; app on 0.0.42 does not, and neither does someone who runs setup.exe by hand.
;
; Nothing is stopped without a yes. A silent install (/S) can't be asked, so it ends unchanged.

; Resolved here: inside the macro it would be the folder of Tauri's installer script.
!define STOP_BRAIN_SCRIPT "${__FILEDIR__}\stop-brain.ps1"

!macro RunStopBrain ARGS
  nsExec::Exec '"$SYSDIR\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "$PLUGINSDIR\stop-brain.ps1" -Runtime "$INSTDIR\python-runtime" ${ARGS}'
  Pop $R9
!macroend

; Goes on only when nothing runs from the Python folder. Everything else ends the installer.
!macro StopBrain
  ${If} ${FileExists} "$INSTDIR\python-runtime\python.exe"
    InitPluginsDir
    File "/oname=$PLUGINSDIR\stop-brain.ps1" "${STOP_BRAIN_SCRIPT}"
    !insertmacro RunStopBrain ""
    ${If} $R9 == 10
      MessageBox MB_YESNO|MB_ICONQUESTION "Companion Emergence is still running in the background. It has to stop before the update. Stop it now?" /SD IDNO IDYES stop_brain
        SetErrorLevel 1
        Quit
      stop_brain:
      ; Hidden, because clicks on the busy window would run through the next pages afterwards.
      HideWindow
      Banner::show /NOUNLOAD "Stopping Companion Emergence. This can take a few minutes."
      !insertmacro RunStopBrain "-Stop"
      Banner::destroy
      BringToFront
    ${EndIf}
    ${If} $R9 != 0
      MessageBox MB_OK|MB_ICONSTOP "Companion Emergence could not be stopped, so nothing was updated. Restart the computer and try again." /SD IDOK
      SetErrorLevel 1
      Quit
    ${EndIf}
  ${EndIf}
!macroend

; Run by hand, the page after the welcome page offers "Uninstall before installing", and the old
; uninstaller would delete the program under a running brain. So ask when the welcome page is left.
; Tauri includes this file before its pages, and the first page uses up this define. An update from
; the app and a silent install skip the page; NSIS_HOOK_PREINSTALL covers them.
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE StopBrainBeforeUninstall
Function StopBrainBeforeUninstall
  !insertmacro StopBrain
FunctionEnd

!macro NSIS_HOOK_PREINSTALL
  !insertmacro StopBrain
  ; Tauri asks about the open app right after this hook. Asked here too, so that a Cancel comes
  ; before the Python folder is gone.
  !insertmacro CheckIfAppIsRunning "${MAINBINARYNAME}.exe" "${PRODUCTNAME}"
  ; setup.exe only copies over what is there. Files the new version no longer has would stay, the
  ; old version's package record among them, and the brain would go by the old version. Nothing of
  ; the user is in this folder: personas and brain updates are under KINDLED_HOME.
  RMDir /r "$INSTDIR\python-runtime"
!macroend
