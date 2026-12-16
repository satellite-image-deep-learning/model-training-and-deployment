# Practical usability

Rate the task described in the [catalogue](README.md). A library can support local training and offer a separate paid service. Assess the route the entry actually recommends.

| Mark | When to use it |
| --- | --- |
| 🟢 Green | A documented open-source path covers setup, inputs and an example output with compatible dependencies. No external account or payment is required. |
| 🟡 Yellow | A plausible route has a material caveat such as mandatory credentials, cost, restricted weights, unclear licences, incomplete setup or an uncertain runtime. |
| 🔴 Red | A required step is confirmed unavailable and there is no viable alternative. Examples include a discontinued endpoint or a missing checkpoint with no download or training route. |
| Unmarked | Background reading, news, conceptual guidance or insufficient evidence for a decision. Record the reason in the CSV. |

A yellow cloud service may be well documented. Its colour warns about access requirements. Age, a failed automated request or an archived repository alone cannot establish a blocker. Check for mirrors, current documentation, a local route or companion training code.

## What counts as a usable example?

| Resource | Evidence to look for |
| --- | --- |
| Training or evaluation | Data and split, preprocessing, configuration, runtime, hardware, command and expected metric or artefact |
| API or application | Weights or training route, startup steps, example input and response, required databases or external services |
| Serving or optimisation | Supported formats, operators, accelerator and driver requirements, conversion and prediction examples |
| Cloud workflow | Region, account eligibility, roles, quotas, costs, deployment and cleanup |
| Tutorial or notebook | Accessible steps, data, dependencies and output, including any subscription or hosted notebook requirement |
| Edge or onboard system | Hardware, memory and power constraints, toolchain and an accessible implementation |

[USABILITY.csv](USABILITY.csv) records the reviewed scope, date, licence, evidence and decision. A source revision pins the inspected code where possible. Web pages can change. The software licence does not establish rights to data or weights. Reviews are based on documentation and source inspection without executing workloads.

Use the [contributor prompt](CONTRIBUTING.md#prompt-to-copy) for each new destination.
