# GPU node pool added to the AKS cluster from aks-terraform-gitops.
# Tainted so only GPU workloads schedule here; scales to zero outside business hours.

variable "aks_cluster_id" {
  description = "ID of the existing AKS cluster"
  type        = string
}

variable "node_subnet_id" {
  description = "Subnet for the GPU nodes"
  type        = string
}

resource "azurerm_kubernetes_cluster_node_pool" "gpu" {
  name                  = "gpu"
  kubernetes_cluster_id = var.aks_cluster_id
  vm_size               = "Standard_NC4as_T4_v3" # 1x NVIDIA T4, 4 vCPU, 28 GiB
  vnet_subnet_id        = var.node_subnet_id
  auto_scaling_enabled  = true
  min_count             = 0
  max_count             = 4
  zones                 = ["1", "2"]
  node_labels = {
    accelerator = "nvidia"
  }
  node_taints = ["sku=gpu:NoSchedule"]
  tags = {
    workload   = "fraud-scoring"
    managed_by = "terraform"
  }

  upgrade_settings {
    max_surge = "1"
  }
}
