# Pricing

When you create an Endpoint, you can select the instance type to deploy and scale your model according to an hourly rate.
Inference Endpoints is accessible to Hugging Face accounts with an active subscription and credits added. We recommend enabling automatic recharge to avoid service disruptions after credits are exhausted. A user or organization account will be charged for the compute resources used while successfully deployed Endpoints (ready to serve) are *initializing* and in a *running* state.

Below, you can find the hourly pricing for all available instances and accelerators, and examples of how costs are calculated:
While the prices are shown by the hour, the actual cost is billed per minute. An instance costs the same in every region.

## CPU Instances

The table below shows currently available CPU instances and their hourly pricing. If the instance type cannot be selected in the application, you need to [request quota](https://endpoints.huggingface.co/contact) to use it.

| Instance Type | Instance Size | Hourly rate | vCPUs | Memory | Architecture                                     |
| ------------- | ------------- | ----------- | ----- | ------ | ------------------------------------------------ |
| intel-spr     | x1            | $0.033      | 1     | 2 GB   | Intel Sapphire Rapids                            |
| intel-spr     | x2            | $0.067      | 2     | 4 GB   | Intel Sapphire Rapids                            |
| intel-spr     | x4            | $0.134      | 4     | 8 GB   | Intel Sapphire Rapids                            |
| intel-spr     | x8            | $0.268      | 8     | 16 GB  | Intel Sapphire Rapids                            |
| intel-spr     | x16           | $0.536      | 16    | 32 GB  | Intel Sapphire Rapids                            |
| *intel-xeon*  | *x1*          | *$0.060*    | *1*   | *2 GB* | *Intel Xeon - Deprecated from December 31, 2026* |
| *intel-xeon*  | *x2*          | *$0.120*    | *2*   | *4 GB* | *Intel Xeon - Deprecated from December 31, 2026* |
| *intel-xeon*  | *x4*          | *$0.240*    | *4*   | *8 GB* | *Intel Xeon - Deprecated from December 31, 2026* |
| *intel-xeon*  | *x8*          | *$0.480*    | *8*   | *16 GB*| *Intel Xeon - Deprecated from December 31, 2026* |

## GPU Instances

The table below shows currently available GPU instances and their hourly pricing. If the instance type cannot be selected in the application, you need to [request quota](https://endpoints.huggingface.co/contact) to use it.

| Instance Type       | Instance Size | Hourly rate | GPUs | Memory  | Architecture                  |
| ------------------- | ------------- | ----------- | ---- | ------- | ----------------------------- |
| nvidia-t4           | x1            | $0.5        | 1    | 16 GB   | NVIDIA T4                     |
| nvidia-t4           | x4            | $3          | 4    | 64 GB   | NVIDIA T4                     |
| nvidia-l4           | x1            | $0.8        | 1    | 24 GB   | NVIDIA L4                     |
| nvidia-l4           | x4            | $3.8        | 4    | 96 GB   | NVIDIA L4                     |
| nvidia-a10g         | x1            | $1          | 1    | 24 GB   | NVIDIA A10G                   |
| nvidia-a10g         | x4            | $5          | 4    | 96 GB   | NVIDIA A10G                   |
| nvidia-l40s         | x1            | $1.8        | 1    | 48 GB   | NVIDIA L40S                   |
| nvidia-l40s         | x4            | $8.3        | 4    | 192 GB  | NVIDIA L40S                   |
| nvidia-l40s         | x8            | $23.5       | 8    | 384 GB  | NVIDIA L40S                   |
| nvidia-a100         | x1            | $2.5        | 1    | 80 GB   | NVIDIA A100                   |
| nvidia-a100         | x2            | $5          | 2    | 160 GB  | NVIDIA A100                   |
| nvidia-a100         | x4            | $10         | 4    | 320 GB  | NVIDIA A100                   |
| nvidia-a100         | x8            | $20         | 8    | 640 GB  | NVIDIA A100                   |
| nvidia-rtx-pro-6000 | x1            | $2.75       | 1    | 96 GB   | NVIDIA RTX PRO 6000 Blackwell |
| nvidia-rtx-pro-6000 | x2            | $5.5        | 2    | 192 GB  | NVIDIA RTX PRO 6000 Blackwell |
| nvidia-rtx-pro-6000 | x4            | $11         | 4    | 384 GB  | NVIDIA RTX PRO 6000 Blackwell |
| nvidia-rtx-pro-6000 | x8            | $22         | 8    | 768 GB  | NVIDIA RTX PRO 6000 Blackwell |
| nvidia-h200         | x1            | $5          | 1    | 141 GB  | NVIDIA H200                   |
| nvidia-h200         | x2            | $10         | 2    | 282 GB  | NVIDIA H200                   |
| nvidia-h200         | x4            | $20         | 4    | 564 GB  | NVIDIA H200                   |
| nvidia-h200         | x8            | $40         | 8    | 1128 GB | NVIDIA H200                   |

## INF2 Instances

The table below shows currently available INF2 instances and their hourly pricing. If the instance type cannot be selected in the application, you need to [request quota](https://endpoints.huggingface.co/contact) to use it.

| Instance Type | Instance Size | Hourly rate | Accelerators | Accelerator Memory | RAM    | Architecture    |
| ------------- | ------------- | ----------- | ------------ | ------------------ | ------ | --------------- |
| inf2          | x1            | $1.95       | 1            | 32 GB              | 124 GB | AWS Inferentia2 |
| inf2          | x12           | $12         | 12           | 384 GB             | 760 GB | AWS Inferentia2 |

## Pricing examples

The following example pricing scenarios demonstrate how costs are calculated. You can find the hourly rate for all instance types and sizes in the tables above. Use the following formula to calculate the costs:

```
instance hourly rate * ((hours * # min replica) + (scale-up hrs * # additional replicas))
```

### Basic Example

* CPU intel-spr x2 (2x vCPUs 4GB RAM)
* Autoscaling (minimum 1 replica, maximum 1 replica)

**hourly cost**
```
instance hourly rate * (hours * # min replica) = hourly cost
$0.067/hr * (1hr * 1 replica) = $0.067/hr
```

**monthly cost**
```
instance hourly rate * (hours * # min replica) = monthly cost
$0.067/hr * (730hr * 1 replica) = $48.91/month
```

![basic-chart](https://raw.githubusercontent.com/huggingface/hf-endpoints-documentation/main/assets/basic-chart.png)

### Advanced Example

* GPU nvidia-t4 x1 (1x GPU 16GB)
* Autoscaling (minimum 1 replica, maximum 3 replica), every hour a spike in traffic scales the Endpoint from 1 to 3 replicas for 15 minutes

**hourly cost**
```
instance hourly rate * ((hours * # min replica) + (scale-up hrs * # additional replicas)) = hourly cost
$0.5/hr * ((1hr * 1 replica) + (0.25hr * 2 replicas)) = $0.75/hr
```

**monthly cost**
```
instance hourly rate * ((hours * # min replica) + (scale-up hrs * # additional replicas)) = monthly cost
$0.5/hr * ((730hr * 1 replica) + (182.5hr * 2 replicas)) = $547.5/month
```

![advanced-chart](https://raw.githubusercontent.com/huggingface/hf-endpoints-documentation/main/assets/advanced-chart.png)
