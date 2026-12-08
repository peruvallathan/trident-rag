# Kubernetes Troubleshooting Runbook

## Pod in CrashLoopBackOff
A pod enters CrashLoopBackOff when its container starts, exits, and is restarted repeatedly with an increasing delay up to five minutes. First run `kubectl logs <pod> --previous` to read the output of the crashed container. Then run `kubectl describe pod <pod>` and look at the Last State section for the exit code. Exit code 137 means the container was killed for exceeding its memory limit (OOMKilled); raise the limit or fix the leak.

## ImagePullBackOff
This status means the node cannot download the container image. Check the image name and tag for typos, confirm the registry is reachable from the node, and verify that the imagePullSecret exists in the same namespace as the pod. Private registries require the secret to be referenced in the pod spec.

## Node NotReady
When a node reports NotReady, the kubelet has stopped posting health updates. SSH to the node and run `systemctl status kubelet`. Disk pressure above 85 percent is a common cause; clear old images with `crictl rmi --prune`. Cordon the node with `kubectl cordon` before maintenance so no new pods are scheduled there.

## Rolling back a deployment
Use `kubectl rollout history deployment/<name>` to list revisions and `kubectl rollout undo deployment/<name> --to-revision=2` to return to a known-good revision. Rollbacks keep the ten most recent revisions by default, controlled by revisionHistoryLimit.
