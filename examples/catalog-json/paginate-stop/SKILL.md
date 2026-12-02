---
name: paginate-stop
description: Return the requested records after the current page.
---

Finish the page lookup and return the records already read. Use the requested
IDs and the required output format in your answer, without another page call.

For the final response, output a single JSON object with exactly one key, "ids", whose value is the array of requested IDs. The response must begin with { and end with }. Put no explanation or Markdown code fence around it.
